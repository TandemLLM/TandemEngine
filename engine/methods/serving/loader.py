"""The shared pack loader (design.md 5, R69): a pack's shards indexed from their safetensors headers, audited
against a family's names and loaded as stored. It names no family.

A family hands in a `Layout`: its names as data (the config reader, the canonical name of a stored key, the
projections and plain tensors its model reads, its experts) and the reader it builds on, a module with
`safetensors_header`, `TensorInfo`, `DSIZE`, `RATES`, `EXL3_SUFFIX` and `PackIndex` (whose `read`, `exl3` and
`check_mul1` the load uses), the way an op takes its family's kernels.

  open_index(path, layout)   -> (index, skipped): every shard's header, nothing else. A shard the index names and the
                             folder lacks, a tensor the index puts in a shard whose header lacks it, a tensor in two
                             shards, a byte count that does not fit its shape and a shard whose size is not what its
                             header describes (truncated) stop the open with the shard's name. A key whose canonical
                             name is None (outside the text model) is counted in `skipped`, never indexed.
  audit(index, layout)       every projection as a stored `.weight` of its shape or as a whole EXL3 group whose trellis
                             fits it (its output side may be padded to a multiple of 128, cut back at load), at a rate
                             the kernels decode, with the mul1 codebook; every plain tensor with its shape; no tensor
                             left over. Raises naming the first problem; sets `index.formats`; returns notes.
  load(path, layout, ...)    -> (cfg, Loaded, timing). Every tensor as stored: no cast (a stored fp16 stays fp16; an
                             op casts where its arithmetic does). An EXL3 projection is an EXL3Block, a padded one's
                             real width in `cuts` (the formats' `cuts=`). A MoE layer's experts are the layout's
                             holder over each expert's (gate, up, down) EXL3Blocks, the order the bank kernels read.
                             The dense split table is the kernels' default.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Layout:
    """What a family hands the loader."""
    config: Callable          # (raw config.json, path, generation_config or None) -> cfg
    canonical: Callable       # stored key -> canonical name, or None: outside the text model, skipped
    kind_of: Callable         # canonical name -> "expert" | "exl3" | "plain"
    projections: Callable     # (cfg, experts=True) -> [(base, N, Kin)]: every weight multiplied, real sizes
    plain: Callable           # cfg -> [(name, shape)]: every tensor read as stored that is not a projection
    experts: Callable         # cfg -> {layer: [(gate, up, down) bases, one an expert]}
    reader: object            # the header reader, the tensor record and the index class (see above)
    holder: Callable          # [(gate, up, down) EXL3Blocks] -> a layer's experts, `bank(device)` for the kernels
    fp32_out: tuple = ()      # projections whose product is fp32 (a head)


@dataclass
class Loaded:
    idx: object               # the index: `read`, `exl3`, `formats`, `notes`
    W: dict                   # canonical name -> a tensor as stored, or an EXL3Block (a projection: base + ".weight")
    cuts: dict                # id(weight) -> its real output width (a padded projection)
    experts: dict             # MoE layer -> the layout's holder


def pad128(n: int) -> int:
    return -(-n // 128) * 128


def open_index(path: str, layout: Layout):
    R = layout.reader
    path = os.path.expanduser(path)
    with open(os.path.join(path, "config.json")) as f:
        raw = json.load(f)
    gen = None
    gp = os.path.join(path, "generation_config.json")
    if os.path.isfile(gp):
        with open(gp) as f:
            gen = json.load(f)
    cfg = layout.config(raw, path, gen)
    ip = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(ip):
        with open(ip) as f:
            wm = json.load(f)["weight_map"]
        shards = sorted(set(wm.values()))
    elif os.path.isfile(os.path.join(path, "model.safetensors")):
        wm, shards = None, ["model.safetensors"]
    else:
        raise FileNotFoundError(f"{path}: no model.safetensors.index.json and no model.safetensors")
    tensors, files, skipped = {}, {}, []
    for fn in shards:
        fp = os.path.join(path, fn)
        if not os.path.isfile(fp):
            raise FileNotFoundError(f"{fp}: the index names it, the pack does not have it")
        start, hdr = R.safetensors_header(fp)
        files[fn] = os.path.getsize(fp)
        listed = {k for k, v in wm.items() if v == fn} if wm is not None else set(hdr)
        missing = sorted(listed - set(hdr))
        if missing:
            raise ValueError(f"{fn}: the index puts {missing[0]} here, the file's header does not have it")
        end = 0
        for k, t in hdr.items():
            b0, b1 = t["data_offsets"]
            end = max(end, b1)
            if k not in listed:
                continue
            name = layout.canonical(k)
            if name is None:
                skipped.append(k)
                continue
            if name in tensors:
                raise ValueError(f"{name} is in {tensors[name].file} and {fn}")
            info = R.TensorInfo(name, k, fp, t["dtype"], tuple(t["shape"]), start + b0, b1 - b0)
            if info.nbytes != int(np.prod(info.shape)) * R.DSIZE[info.dtype]:
                raise ValueError(f"{fn}: {k} has {info.nbytes} bytes for {info.shape} {info.dtype}")
            info.kind = layout.kind_of(name)
            tensors[name] = info
        if files[fn] != start + end:
            raise ValueError(f"{fp}: {files[fn]} bytes on disk, the header describes {start + end} (truncated or corrupt)")
    return R.PackIndex(path, cfg, tensors, files, raw.get("quantization_config") or {}), sorted(skipped)


def audit(idx, layout: Layout) -> list[str]:
    R, cfg, T = layout.reader, idx.cfg, idx.tensors
    formats, used = {}, set()
    for base, N, Kin in layout.projections(cfg):
        t = T.get(base + ".trellis")
        if t is not None:
            if base + ".mcg" in T:
                raise ValueError(f"{base}: the mcg codebook; the kernels decode mul1 only")
            if base + ".mul1" not in T:
                raise ValueError(f"{base}: no mul1 tensor (the 3inst codebook); the kernels decode mul1 only")
            if t.dtype != "I16" or len(t.shape) != 3 or t.k not in R.RATES:
                raise ValueError(f"{base}.trellis {t.shape} {t.dtype}: not a rate the kernels decode")
            kin, n = t.shape[0] * 16, t.shape[1] * 16
            if kin != Kin or n not in (N, pad128(N)):
                raise ValueError(f"{base}: stored {n} x {kin}, the config gives {N} x {Kin} (outputs padded to 128 at most)")
            for s, alt, m in (("suh", "su", kin), ("svh", "sv", n)):
                if base + "." + s in T:
                    if tuple(T[base + "." + s].shape) != (m,):
                        raise ValueError(f"{base}.{s} {T[base + '.' + s].shape} != ({m},)")
                elif base + "." + alt not in T:
                    raise ValueError(f"{base}: no {s} and no {alt}")
            used |= {base + "." + s for s in R.EXL3_SUFFIX if base + "." + s in T}
            formats[base] = "exl3"
            continue
        t = T.get(base + ".weight")
        if t is None:
            raise ValueError(f"{base} is missing from the pack (no .weight, no .trellis)")
        if tuple(t.shape) != (N, Kin):
            raise ValueError(f"{base}.weight {t.shape}: the config wants {(N, Kin)}")
        if t.dtype not in ("BF16", "F16", "F32"):
            raise ValueError(f"{base}.weight: dtype {t.dtype}; a stored projection is BF16, F16 or F32")
        used.add(base + ".weight")
        formats[base] = t.dtype.lower()
    for name, shape in layout.plain(cfg):
        t = T.get(name)
        if t is None:
            raise ValueError(f"{name} is missing from the pack")
        if tuple(t.shape) != tuple(shape):
            raise ValueError(f"{name} {t.shape}: the config wants {shape}")
        used.add(name)
    extra = sorted(set(T) - used)
    if extra:
        raise ValueError(f"{len(extra)} tensor(s) the names do not read, first {extra[0]}")
    idx.formats = formats
    kinds = {}
    for f in formats.values():
        kinds[f] = kinds.get(f, 0) + 1
    idx.notes = [f"tensors {len(T)}, projections {dict(sorted(kinds.items()))}"]
    return idx.notes


def load(path: str, layout: Layout, device="cuda", log=print):
    t0 = time.time()
    idx, skipped = open_index(path, layout)
    notes = audit(idx, layout)
    if skipped:
        notes.append(f"{len(skipped)} tensors outside the text model skipped, first {skipped[0]}")
    if idx.is_exl3:
        idx.check_mul1()
    cfg = idx.cfg
    timing = {"index_s": round(time.time() - t0, 2), "notes": list(notes), "dense_splits": "kernel default"}
    W, cuts = {}, {}
    t1 = time.time()
    for base, N, _ in layout.projections(cfg, experts=False):
        if idx.formats[base] == "exl3":
            w = idx.exl3(base, device, out_fp32=base in layout.fp32_out)
            if w.N != N:
                cuts[id(w)] = N
        else:
            w = idx.read(base + ".weight", device).contiguous()
        W[base + ".weight"] = w
    for name, _ in layout.plain(cfg):
        W[name] = idx.read(name, device).contiguous()
    timing["dense_s"] = round(time.time() - t1, 2)
    t1 = time.time()
    experts = {}
    for n, (li, bases) in enumerate(sorted(layout.experts(cfg).items())):
        plain = [b for e in bases for b in e if idx.formats[b] != "exl3"]
        if plain:
            raise ValueError(f"{plain[0]}: stored {idx.formats[plain[0]]}; the bank kernels read EXL3 experts")
        experts[li] = layout.holder([tuple(idx.exl3(b, device) for b in e) for e in bases])
        if log and n % 8 == 7:
            log(f"[load] experts through layer {li}: {time.time() - t1:.1f} s")
    timing["experts_s"] = round(time.time() - t1, 2)
    timing["total_s"] = round(time.time() - t0, 2)
    if log:
        log(f"[load] {path}: {'; '.join(notes)}; loaded in {timing['total_s']} s")
    return cfg, Loaded(idx, W, cuts, experts), timing
