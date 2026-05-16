"""Lightweight installation check for the DND release repository."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

REQUIRED_MODULES = [
    "torch",
    "transformers",
    "datasets",
    "numpy",
    "pandas",
    "sklearn",
    "openbackdoor",
]


def main() -> None:
    missing = []
    for module in REQUIRED_MODULES:
        try:
            importlib.import_module(module)
        except Exception as exc:  # pragma: no cover - used as an environment check
            missing.append((module, repr(exc)))

    if missing:
        print("Installation check failed.")
        for module, error in missing:
            print(f"- {module}: {error}")
        raise SystemExit(1)

    config_path = Path("configs/dnd_config.json")
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    print("Installation check passed.")
    print(f"DND config: {config_path}")
    print(f"Victim type: {config['victim']['type']}")
    print(f"Trigger set: {', '.join(config['victim']['triggers'])}")
    print(f"Activation threshold: {config['victim']['activation_threshold']}")


if __name__ == "__main__":
    main()
