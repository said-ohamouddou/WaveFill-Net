"""Minimal `@MODELS.register_module()` registry of the classification backbones."""

from __future__ import annotations

from typing import Any


class Registry:
    """Decorator-based name -> class registry."""

    def __init__(self, name: str):
        self.name = name
        self._classes: dict[str, type] = {}

    def register_module(self, name: str | None = None, force: bool = False):
        def deco(cls):
            key = name or cls.__name__
            if not force and key in self._classes:
                raise KeyError(f"{key} already registered in {self.name}")
            self._classes[key] = cls
            return cls
        return deco

    def get(self, name: str) -> type:
        if name not in self._classes:
            raise KeyError(
                f"{name!r} not in registry {self.name}; "
                f"known: {sorted(self._classes)}"
            )
        return self._classes[name]

    def build(self, cfg: Any, **kwargs):
        """Build an instance. cfg must expose NAME (attr or key)."""
        name = (
            getattr(cfg, 'NAME', None)
            if not isinstance(cfg, dict)
            else cfg.get('NAME')
        )
        if name is None:
            raise KeyError("cfg has no NAME field")
        return self.get(name)(cfg, **kwargs)

    def keys(self):
        return self._classes.keys()

    def __contains__(self, name: str) -> bool:
        return name in self._classes


MODELS = Registry('models')


def build_model_from_cfg(cfg, **kwargs):
    return MODELS.build(cfg, **kwargs)
