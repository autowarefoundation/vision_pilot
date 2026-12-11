# SPDX-License-Identifier: Apache-2.0
"""Minimal shared Tenstorrent Blackhole runtime utilities for tt_visionpilot."""

__version__ = "0.24.3"

__all__ = [
    "__version__",
    "api_base",
    "device",
    "io",
    "knobs",
    "ops",
    "precision",
    "server",
    "tensors",
    "trace",
]


def __getattr__(name: str):
    """Load submodules lazily so importing ttaw has no device/torch side effects."""
    if name in __all__ and name != "__version__":
        import importlib

        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
