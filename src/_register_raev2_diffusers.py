"""Register ``src/diffusers`` as the importable package ``raev2_diffusers``."""

from __future__ import annotations

import sys
import types
from pathlib import Path


def register_raev2_diffusers() -> None:
    if "raev2_diffusers" in sys.modules:
        return
    root = Path(__file__).resolve().parent / "diffusers"
    package = types.ModuleType("raev2_diffusers")
    package.__path__ = [str(root)]
    package.__package__ = "raev2_diffusers"
    sys.modules["raev2_diffusers"] = package
