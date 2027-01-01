"""Configuration reader for MiniCPM-o 5.5 (`MiniCPMO` / `minicpmo`).

Reads the 40-layer hybrid GDN + gated GQA + 256E MoE text trunk into a `FlashNextConfig`
subclass (1 residual stream, no PLE n-gram table, no sparse indexer) alongside structured
sub-configs for the mid-merge SigLIP vision tower, Whisper-medium audio encoder, and 20-layer
Llama causal speech-code TTS decoder.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from engine.config import resolve_snapshot
from engine.models.flashnext.config import FlashNextConfig

FAMILY_TYPES = ("minicpmo",)
ARCHITECTURES = ("MiniCPMO",)

KNOWN = {
    "architectures", "model_type", "text_model_type", "mrope_mode", "version",
    "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
    "vocab_size", "rms_norm_eps", "rope_parameters", "rope_theta", "partial_rotary_factor",
    "max_position_embeddings", "layer_types", "full_attention_interval", "linear_conv_kernel_dim",
    "linear_key_head_dim", "linear_value_head_dim", "linear_num_key_heads", "linear_num_value_heads",
    "num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size",
    "eos_token_id", "mtp_num_hidden_layers",
    "query_num", "image_size", "drop_vision_last_layer", "batch_vision_input", "use_image_id",
    "vision_batch_size", "insert_layer_id", "downsample_mode", "slice_mode", "slice_config",
    "vision_config", "init_vision", "init_audio", "init_tts", "audio_pool_step",
    "audio_chunk_length", "stream_input", "listen_speak_type", "audio_config", "tts_config",
    "duplex_slot_protocol", "quantization_config",
}
IGNORED = {
    "auto_map", "attention_dropout", "bos_token_id", "pad_token_id", "dtype", "torch_dtype",
    "initializer_range", "output_router_logits", "router_aux_loss_coef", "use_cache",
    "transformers_version", "intermediate_size",
}
FIXED = {
    "attention_bias": False,
    "mamba_ssm_dtype": "float32",
    "mtp_use_dedicated_embeddings": False,
    "hidden_act": "silu",
    "attn_output_gate": True,
    "tie_word_embeddings": False,
    "mlp_only_layers": [],
}
ROPE_FIXED = {"rope_type": "default", "mrope_interleaved": True}
ROPE_KNOWN = {"rope_theta", "partial_rotary_factor", "mrope_section", "rope_type", "mrope_interleaved"}


def is_minicpm_o(raw: dict) -> bool:
    archs = raw.get("architectures") or ()
    mtype = str(raw.get("model_type", ""))
    return mtype in FAMILY_TYPES or any(a in ARCHITECTURES for a in archs)


@dataclass
class MiniCPMOVisionConfig:
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    patch_size: int = 14
    image_size: int = 980
    layer_norm_eps: float = 1e-6
    insert_layer_id: int = 6
    downsample_mode: str = "16x"
    scale_resolution: int = 448
    max_slice_nums: int = 9
    slice_mode: bool = True
    out_hidden_size: int = 2048
    norm_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    norm_std: tuple[float, float, float] = (0.5, 0.5, 0.5)
    # Kept compatible with server/app.py's VisionConfig attribute access:
    image_token_id: int = 248056
    spatial_merge_size: int = 4

    @property
    def depth(self) -> int:
        return self.num_hidden_layers

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def pos_edge(self) -> int:
        return self.image_size // self.patch_size


@dataclass
class MiniCPMOAudioConfig:
    d_model: int = 1024
    encoder_layers: int = 24
    encoder_attention_heads: int = 16
    encoder_ffn_dim: int = 4096
    num_mel_bins: int = 80
    max_source_positions: int = 1500
    pool_step: int = 5
    out_hidden_size: int = 2048
    sample_rate: int = 16000
    n_fft: int = 400
    hop_length: int = 160
    audio_token_id: int = 248076
    audio_start_token_id: int = 248070
    audio_end_token_id: int = 248071


@dataclass
class MiniCPMOTTSConfig:
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_hidden_layers: int = 20
    num_attention_heads: int = 12
    num_key_value_heads: int = 12
    max_position_embeddings: int = 4096
    llm_dim: int = 2048
    num_audio_tokens: int = 6562
    num_text_tokens: int = 248144
    audio_bos_token_id: int = 248100
    text_eos_token_id: int = 248101
    normalize_projected_hidden: bool = True
    normalize_projected_hidden_type: str = "l2_norm"
    normalize_projected_hidden_spk: bool = True
    num_spk_embs: int = 0
    disable_spk_emb: bool = True
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def eos_code(self) -> int:
        return self.num_audio_tokens - 1


@dataclass
class MiniCPMOConfig(FlashNextConfig):
    arch: str = "minicpm_o"
    tie_word_embeddings: bool = False
    mrope_mode: str = "canvas"
    init_vision: bool = True
    init_audio: bool = True
    init_tts: bool = True
    duplex_slot_protocol: bool = True
    vision_cfg: MiniCPMOVisionConfig = field(default_factory=MiniCPMOVisionConfig)
    audio_cfg: MiniCPMOAudioConfig = field(default_factory=MiniCPMOAudioConfig)
    tts_cfg: MiniCPMOTTSConfig = field(default_factory=MiniCPMOTTSConfig)


def config_from_dict(raw: dict, path: str = "", gen: dict | None = None,
                     pre: dict | None = None) -> MiniCPMOConfig:
    rope = dict(raw.get("rope_parameters") or {})
    n = int(raw["num_hidden_layers"])
    lt = raw.get("layer_types")
    if lt is None:
        step = int(raw.get("full_attention_interval", 4))
        lt = ["linear_attention" if (i + 1) % step else "full_attention" for i in range(n)]
    eos = raw.get("eos_token_id")
    eos = eos[0] if isinstance(eos, list) else eos
    gen_eos: list[int] = []
    if gen:
        e = gen.get("eos_token_id")
        gen_eos = e if isinstance(e, list) else ([int(e)] if e is not None else [])
    hidden = int(raw["hidden_size"])

    vc = dict(raw.get("vision_config") or {})
    sc = dict(raw.get("slice_config") or {})
    pre = dict(pre or {})
    ds_mode = str(raw.get("downsample_mode", pre.get("downsample_mode", "16x")))
    v_cfg = MiniCPMOVisionConfig(
        hidden_size=int(vc.get("hidden_size", 1152)),
        intermediate_size=int(vc.get("intermediate_size", 4304)),
        num_hidden_layers=int(vc.get("num_hidden_layers", 27)),
        num_attention_heads=int(vc.get("num_attention_heads", 16)),
        patch_size=int(vc.get("patch_size", sc.get("patch_size", 14))),
        image_size=int(vc.get("image_size", 980)),
        layer_norm_eps=float(vc.get("layer_norm_eps", 1e-6)),
        insert_layer_id=int(vc.get("insert_layer_id", raw.get("insert_layer_id", 6))),
        downsample_mode=ds_mode,
        scale_resolution=int(sc.get("scale_resolution", raw.get("image_size", 448))),
        max_slice_nums=int(sc.get("max_slice_nums", pre.get("max_slice_nums", 9))),
        slice_mode=bool(raw.get("slice_mode", pre.get("slice_mode", True))),
        out_hidden_size=hidden,
        norm_mean=tuple(float(x) for x in pre.get("norm_mean", (0.5, 0.5, 0.5))),
        norm_std=tuple(float(x) for x in pre.get("norm_std", (0.5, 0.5, 0.5))),
        spatial_merge_size=4 if ds_mode == "16x" else 2,
    )

    ac = dict(raw.get("audio_config") or {})
    a_cfg = MiniCPMOAudioConfig(
        d_model=int(ac.get("d_model", 1024)),
        encoder_layers=int(ac.get("encoder_layers", ac.get("num_hidden_layers", 24))),
        encoder_attention_heads=int(ac.get("encoder_attention_heads", 16)),
        encoder_ffn_dim=int(ac.get("encoder_ffn_dim", 4096)),
        num_mel_bins=int(ac.get("num_mel_bins", 80)),
        max_source_positions=int(ac.get("max_source_positions", 1500)),
        pool_step=int(raw.get("audio_pool_step", pre.get("audio_pool_step", 5))),
        out_hidden_size=hidden,
    )

    tc = dict(raw.get("tts_config") or {})
    t_cfg = MiniCPMOTTSConfig(
        hidden_size=int(tc.get("hidden_size", 768)),
        intermediate_size=int(tc.get("intermediate_size", 3072)),
        num_hidden_layers=int(tc.get("num_hidden_layers", 20)),
        num_attention_heads=int(tc.get("num_attention_heads", 12)),
        num_key_value_heads=int(tc.get("num_key_value_heads", 12)),
        max_position_embeddings=int(tc.get("max_position_embeddings", 4096)),
        llm_dim=int(tc.get("llm_dim", tc.get("llm_hidden_size", hidden))),
        num_audio_tokens=int(tc.get("num_audio_tokens", 6562)),
        num_text_tokens=int(tc.get("num_text_tokens", 248144)),
        audio_bos_token_id=int(tc.get("audio_bos_token_id", 248100)),
        text_eos_token_id=int(tc.get("text_eos_token_id", 248101)),
        normalize_projected_hidden=bool(tc.get("normalize_projected_hidden", True)),
        normalize_projected_hidden_type=str(tc.get("normalize_projected_hidden_type", "l2_norm")),
        normalize_projected_hidden_spk=bool(tc.get("normalize_projected_hidden_spk", True)),
        num_spk_embs=int(tc.get("num_spk_embs", 0)),
        disable_spk_emb=bool(tc.get("disable_spk_emb", True)),
    )

    cfg = MiniCPMOConfig(
        path=path,
        hidden_size=hidden,
        num_hidden_layers=n,
        num_attention_heads=int(raw["num_attention_heads"]),
        num_key_value_heads=int(raw["num_key_value_heads"]),
        head_dim=int(raw.get("head_dim") or hidden // int(raw["num_attention_heads"])),
        vocab_size=int(raw["vocab_size"]),
        rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
        rope_theta=float(rope.get("rope_theta", raw.get("rope_theta", 1e7))),
        partial_rotary_factor=float(rope.get("partial_rotary_factor", raw.get("partial_rotary_factor", 0.25))),
        max_position_embeddings=int(raw.get("max_position_embeddings", 262144)),
        layer_types=list(lt),
        linear_conv_kernel_dim=int(raw.get("linear_conv_kernel_dim", 4)),
        linear_key_head_dim=int(raw.get("linear_key_head_dim", 128)),
        linear_value_head_dim=int(raw.get("linear_value_head_dim", 128)),
        linear_num_key_heads=int(raw.get("linear_num_key_heads", 16)),
        linear_num_value_heads=int(raw.get("linear_num_value_heads", 32)),
        output_gate_type="silu",
        num_experts=int(raw["num_experts"]),
        num_experts_per_tok=int(raw["num_experts_per_tok"]),
        moe_intermediate_size=int(raw["moe_intermediate_size"]),
        shared_expert_intermediate_size=int(raw["shared_expert_intermediate_size"]),
        norm_topk_prob=True,
        hc_count=1,
        hc_lowrank=0,
        ple_layer_ids=[],
        ple_embed_dim=hidden,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=0,
        ngram_vocab_size_base=0,
        make_ngram_vocab_size_divisible_by=1,
        seed=0,
        split_ngram_parts=1,
        indexer_n_heads=None,
        indexer_head_dim=None,
        indexer_budget=None,
        indexer_compress_ratio=None,
        eos_token_id=int(eos if eos is not None else -1),
        mtp_num_hidden_layers=int(raw.get("mtp_num_hidden_layers", 0)),
        eos_token_ids=gen_eos or ([int(eos)] if eos is not None else []),
        mrope_section=list(rope.get("mrope_section", [11, 11, 10])),
        mrope_mode=str(raw.get("mrope_mode", "canvas")),
        init_vision=bool(raw.get("init_vision", True)),
        init_audio=bool(raw.get("init_audio", True)),
        init_tts=bool(raw.get("init_tts", True)),
        duplex_slot_protocol=bool(raw.get("duplex_slot_protocol", True)),
        vision_cfg=v_cfg,
        audio_cfg=a_cfg,
        tts_cfg=t_cfg,
    )
    validate(cfg, raw, rope)
    return cfg


def validate(cfg: MiniCPMOConfig, raw: dict, rope: dict) -> None:
    unknown = sorted(set(raw) - KNOWN - IGNORED - set(FIXED))
    if unknown:
        raise ValueError(f"MiniCPM-o config field(s) this engine does not know: {', '.join(unknown)}")
    for k, want in FIXED.items():
        if k in raw and raw[k] != want:
            raise ValueError(f"MiniCPM-o config {k}={raw[k]!r}: this engine implements {want!r} only")
    unknown_r = sorted(set(rope) - ROPE_KNOWN)
    if unknown_r:
        raise ValueError(f"MiniCPM-o rope_parameters field(s) this engine does not know: {', '.join(unknown_r)}")
    for k, want in ROPE_FIXED.items():
        if k in rope and rope[k] != want:
            raise ValueError(f"MiniCPM-o rope_parameters {k}={rope[k]!r}: this engine implements {want!r} only")
    if sum(cfg.mrope_section) * 2 != cfg.rotary_dim:
        raise ValueError(f"mrope_section {cfg.mrope_section} does not cover rotary_dim {cfg.rotary_dim}")
    if len(cfg.layer_types) != cfg.num_hidden_layers or set(cfg.layer_types) - {"linear_attention", "full_attention"}:
        raise ValueError(f"layer_types must name {cfg.num_hidden_layers} linear_attention/full_attention layers")
    if not 0 < cfg.num_experts_per_tok <= cfg.num_experts:
        raise ValueError("num_experts_per_tok out of range")
    if cfg.linear_num_value_heads % cfg.linear_num_key_heads:
        raise ValueError("linear_num_value_heads must be a multiple of linear_num_key_heads")


def load_minicpm_o_config(path: str | None = None) -> MiniCPMOConfig:
    snap = resolve_snapshot(path)
    with open(os.path.join(snap, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    if not is_minicpm_o(raw):
        raise ValueError(f"{snap}: not a MiniCPM-o config")
    gen = None
    gp = os.path.join(snap, "generation_config.json")
    if os.path.isfile(gp):
        with open(gp, encoding="utf-8") as f:
            gen = json.load(f)
    pre = None
    pp = os.path.join(snap, "preprocessor_config.json")
    if os.path.isfile(pp):
        with open(pp, encoding="utf-8") as f:
            pre = json.load(f)
    return config_from_dict(raw, snap, gen, pre)
