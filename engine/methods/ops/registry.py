"""The ops by name (ENG-496, R20; design 3.1's registry): an op's file registers its class when it is imported, so a
new op is added in one place and no shared file is edited for it. Nothing here imports an op (D48)."""

from __future__ import annotations

from engine.methods.ops.base import Op

_OPS: dict[str, type] = {}


def register(cls: type) -> type:
    """Class decorator: the op under its `name`. A second class under a taken name is refused."""
    if not (isinstance(cls, type) and issubclass(cls, Op)) or not cls.name:
        raise TypeError(f"{cls!r}: an Op subclass with a name")
    got = _OPS.get(cls.name)
    if got is not None and got is not cls and (got.__module__, got.__qualname__) != (cls.__module__, cls.__qualname__):
        raise ValueError(f"op {cls.name!r} is {got.__module__}.{got.__qualname__} already")
    _OPS[cls.name] = cls
    return cls


def get(name: str) -> type:
    try:
        return _OPS[name]
    except KeyError:
        raise KeyError(f"no op {name!r} registered (imported); known: {sorted(_OPS)}") from None


def names() -> list[str]:
    return sorted(_OPS)
