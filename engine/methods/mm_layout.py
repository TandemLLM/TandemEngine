"""An image context whose rotary layout is the model's own: engine/vision.py's `MMContext` with the two layout
functions handed in.

`MMContext` places a request's image rows over their placeholders, encodes each image once (the embedding cache),
gives the caches `key_ids` and hands a prompt chunk its rows and rotary (`rows`). The rotary layout in it is
engine/vision.py's own: `rope_positions` for every prompt row's (t, h, w) coordinates and the delta after the
prompt, `mrope_axes` for which axis each rotary frequency reads. A model whose vendor lays an image out another way
hands its own two functions, with the same signatures:

  positions(n, spans, grids, merge) -> ([3, n] long, delta)
  axes(rotary_dim, mrope_section) -> one axis (0 = t, 1 = h, 2 = w) a rotary frequency

Everything else is `MMContext`'s, unchanged. With `positions=rope_positions, axes=mrope_axes` it is `MMContext`.
"""

from __future__ import annotations

from typing import Callable

from engine.vision import EmbedCache, Image, MMContext, Span


class LayoutMM(MMContext):
    """`MMContext` with `positions` and `axes` the model's (see the module). `eng_cfg` gives `rotary_dim` and
    `mrope_section`, as `MMContext` reads them."""

    def __init__(self, ids: list[int], spans: list[Span], images: list[Image], tower, eng_cfg, *,
                 positions: Callable, axes: Callable, cache: EmbedCache | None = None, on_encode=None):
        # MMContext's constructor sets every field; its own layout (the same span checks) is then replaced
        super().__init__(ids, spans, images, tower, eng_cfg, cache=cache, on_encode=on_encode)
        self.pos3, self.delta = positions(self.n, spans, [im.grid for im in images], self.merge)
        self.axes = list(axes(eng_cfg.rotary_dim, list(eng_cfg.mrope_section)))
        if tuple(self.pos3.shape) != (3, self.n):
            raise ValueError(f"positions gave {tuple(self.pos3.shape)} for {self.n} prompt rows")
