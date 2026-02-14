"""Chord progression parsing and preparation for JASCO conditioning.

JASCO accepts chord progressions as a list of (chord_name, onset_time) tuples,
where chord_name follows standard music notation (e.g., 'C', 'Am', 'F#m7')
and onset_time is in seconds.
"""

import logging
import re
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# Standard chord notation examples recognized by the Chordino mapping (194 types)
EXAMPLE_CHORD_PROGRESSIONS = {
    "pop_I_V_vi_IV": [
        ("C", 0.0), ("G", 2.5), ("A:min", 5.0), ("F", 7.5),
    ],
    "jazz_ii_V_I": [
        ("D:min7", 0.0), ("G:7", 2.5), ("C:maj7", 5.0), ("C:maj7", 7.5),
    ],
    "rock_I_IV_V": [
        ("E", 0.0), ("A", 2.5), ("B", 5.0), ("E", 7.5),
    ],
    "blues_12bar_short": [
        ("A", 0.0), ("D", 2.5), ("A", 5.0), ("E", 7.5),
    ],
    "classical_I_vi_IV_V": [
        ("C", 0.0), ("A:min", 2.5), ("F", 5.0), ("G", 7.5),
    ],
}


def parse_chord_string(chord_string: str) -> List[Tuple[str, float]]:
    """Parse a chord progression from a human-readable string format.

    Accepts formats like:
        "(C, 0.0), (G, 2.5), (Am, 5.0), (F, 7.5)"
        "C@0.0, G@2.5, Am@5.0, F@7.5"
        "C 0.0, G 2.5, Am 5.0, F 7.5"

    Args:
        chord_string: String representation of chord progression.

    Returns:
        List of (chord_name, onset_time) tuples.
    """
    chords = []

    # Try parenthesized format: (chord, time), ...
    paren_pattern = r'\(([^,]+),\s*([\d.]+)\)'
    matches = re.findall(paren_pattern, chord_string)
    if matches:
        for chord_name, time_str in matches:
            chords.append((chord_name.strip(), float(time_str)))
        return chords

    # Try @-separated format: chord@time, ...
    at_pattern = r'([A-Ga-g][^@,]*?)@([\d.]+)'
    matches = re.findall(at_pattern, chord_string)
    if matches:
        for chord_name, time_str in matches:
            chords.append((chord_name.strip(), float(time_str)))
        return chords

    # Try space-separated format: chord time, chord time, ...
    parts = chord_string.split(",")
    for part in parts:
        tokens = part.strip().split()
        if len(tokens) == 2:
            try:
                chords.append((tokens[0], float(tokens[1])))
            except ValueError:
                continue

    if not chords:
        raise ValueError(
            f"Could not parse chord string: '{chord_string}'. "
            "Expected format: '(C, 0.0), (G, 2.5)' or 'C@0.0, G@2.5'"
        )

    return chords


def parse_chord_progression(
    chords: Optional[str] = None,
    preset: Optional[str] = None,
) -> Optional[List[Tuple[str, float]]]:
    """Parse chord progression from string or preset name.

    Args:
        chords: Chord progression string to parse.
        preset: Name of a preset progression from EXAMPLE_CHORD_PROGRESSIONS.

    Returns:
        List of (chord_name, onset_time) tuples, or None if no input.
    """
    if preset is not None:
        if preset not in EXAMPLE_CHORD_PROGRESSIONS:
            available = list(EXAMPLE_CHORD_PROGRESSIONS.keys())
            raise ValueError(
                f"Unknown chord preset: '{preset}'. Available: {available}"
            )
        progression = EXAMPLE_CHORD_PROGRESSIONS[preset]
        logger.info("Using chord preset '%s': %s", preset, progression)
        return progression

    if chords is not None:
        if isinstance(chords, list):
            return chords
        progression = parse_chord_string(chords)
        logger.info("Parsed chord progression: %s", progression)
        return progression

    return None
