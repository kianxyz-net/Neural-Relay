"""Model registry (orchestrator-owned). See SPEC.md (Models).

Each model module registers factories with ``@register("name")``. A factory takes keyword
hyper-parameters and returns an UNFITTED sklearn estimator operating on X (n, ch, samp).
All learned steps must live inside the estimator so that they are refit per CV fold.
"""
from __future__ import annotations

import importlib

REGISTRY: dict = {}
_MODULES = ["baseline", "riemann", "csp", "bandpower", "mrcp"]
_loaded = False


def register(name: str):
    def deco(fn):
        if name in REGISTRY:
            raise KeyError(f"model {name} registered twice")
        REGISTRY[name] = fn
        return fn
    return deco


def _load():
    global _loaded
    if _loaded:
        return
    _loaded = True
    for m in _MODULES:
        try:
            importlib.import_module(f"{__name__}.{m}")
        except ModuleNotFoundError as e:
            if e.name != f"{__name__}.{m}":
                raise


def build(name: str, **params):
    _load()
    return REGISTRY[name](**params)


def available() -> list[str]:
    _load()
    return sorted(REGISTRY)
