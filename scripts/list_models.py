#!/usr/bin/env python3
"""List available JASCO models and their capabilities.

Usage:
    python scripts/list_models.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.loader import AVAILABLE_MODELS


def main():
    print("Available JASCO Models")
    print("=" * 70)
    print()

    for name, info in AVAILABLE_MODELS.items():
        print(f"  Model: {name}")
        print(f"  Description: {info['description']}")
        print(f"  Conditions: {', '.join(info['conditions'])}")
        print(f"  Duration: {info['duration']}s")
        print()

    print("Chord Presets")
    print("=" * 70)
    print()

    from src.conditioning.chords import EXAMPLE_CHORD_PROGRESSIONS
    for preset_name, progression in EXAMPLE_CHORD_PROGRESSIONS.items():
        chords_str = " -> ".join(f"{c}@{t}s" for c, t in progression)
        print(f"  {preset_name}: {chords_str}")

    print()


if __name__ == "__main__":
    main()
