# generate_eval_param_table.py
"""Generate Sphinx docs from :mod:`PyRth.transient_defaults` dataclasses."""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import types
from dataclasses import fields
from typing import Iterable, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODULE_PATH = os.path.join(ROOT, "PyRth", "transient_defaults.py")
DST = os.path.join(os.path.dirname(__file__), "_autogen_eval_param_table.rst")

if "PyRth" not in sys.modules:
    pkg = types.ModuleType("PyRth")
    pkg.__path__ = [os.path.join(ROOT, "PyRth")]
    sys.modules["PyRth"] = pkg

spec = importlib.util.spec_from_file_location(
    "PyRth.transient_defaults", MODULE_PATH, submodule_search_locations=[os.path.dirname(MODULE_PATH)]
)
defaults = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = defaults
if spec and spec.loader:
    spec.loader.exec_module(defaults)  # type: ignore[attr-defined]
else:
    raise RuntimeError("Unable to load PyRth.transient_defaults")


def format_default(value) -> str:
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, float) and math.isinf(value):
        return "float('inf')" if value > 0 else "-float('inf')"
    return repr(value)


def entries(instance) -> Iterable[Tuple[str, str, str]]:
    for info in sorted(fields(instance), key=lambda field: field.name):
        value = format_default(getattr(instance, info.name))
        yield info.name, value, info.metadata["doc"]


def main():
    count = 0
    with open(DST, "w", encoding="utf-8") as file:
        for title, instance in (
            ("Analysis settings", defaults.DEFAULT_EVAL),
            ("File and figure settings", defaults.DEFAULT_OUTPUT),
        ):
            file.write(f"{title}\n{'~' * len(title)}\n\n")
            for key, value, description in entries(instance):
                file.write(f"``{key}`` (default ``{value}``)\n    {description}\n\n")
                count += 1
    print(f"Wrote {count} entries to {DST}")


if __name__ == "__main__":
    main()
