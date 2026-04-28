"""Bookinator package. `from bookinator import generate` resolves lazily."""
from __future__ import annotations

__all__ = ["generate"]


def __getattr__(name: str):
    if name == "generate":
        from bookinator.generate import generate as _g
        return _g
    raise AttributeError(name)
