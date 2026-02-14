"""High-level builder for assembling JASCO conditioning inputs.

Combines text descriptions, chord progressions, drum audio, and melody
salience into the format expected by JASCO.generate_music().
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import torch

from src.conditioning.chords import parse_chord_progression
from src.conditioning.drums import load_drums_audio

logger = logging.getLogger(__name__)


@dataclass
class ConditioningInputs:
    """Container for all JASCO conditioning inputs."""
    descriptions: List[str]
    chords: Optional[List[Tuple[str, float]]] = None
    drums_wav: Optional[torch.Tensor] = None
    drums_sample_rate: int = 32000
    melody_salience_matrix: Optional[torch.Tensor] = None

    def summary(self) -> str:
        """Return a human-readable summary of active conditions."""
        parts = [f"text='{self.descriptions[0][:50]}...'"]
        if self.chords is not None:
            parts.append(f"chords={len(self.chords)} changes")
        if self.drums_wav is not None:
            dur = self.drums_wav.shape[-1] / self.drums_sample_rate
            parts.append(f"drums={dur:.1f}s")
        if self.melody_salience_matrix is not None:
            parts.append(f"melody=({self.melody_salience_matrix.shape})")
        return ", ".join(parts)


def build_conditioning_inputs(
    descriptions: List[str],
    chords: Optional[str] = None,
    chord_preset: Optional[str] = None,
    drums_path: Optional[str] = None,
    melody_salience_matrix: Optional[torch.Tensor] = None,
    target_sample_rate: int = 32000,
    segment_duration: float = 10.0,
) -> ConditioningInputs:
    """Build a complete set of conditioning inputs for JASCO generation.

    Args:
        descriptions: List of text descriptions for generation.
        chords: Chord progression string (e.g., "(C, 0.0), (G, 2.5)").
        chord_preset: Name of a preset chord progression.
        drums_path: Path to drum audio file.
        melody_salience_matrix: Pre-computed melody salience tensor.
        target_sample_rate: Target sample rate for audio conditions.
        segment_duration: Target duration in seconds.

    Returns:
        ConditioningInputs ready to pass to JASCOGenerator.generate().
    """
    # Parse chords
    chord_progression = parse_chord_progression(chords=chords, preset=chord_preset)

    # Load drums
    drums_wav = None
    drums_sr = target_sample_rate
    if drums_path is not None:
        drums_wav, drums_sr = load_drums_audio(
            drums_path,
            target_sample_rate=target_sample_rate,
            segment_duration=segment_duration,
        )

    inputs = ConditioningInputs(
        descriptions=descriptions,
        chords=chord_progression,
        drums_wav=drums_wav,
        drums_sample_rate=drums_sr,
        melody_salience_matrix=melody_salience_matrix,
    )

    logger.info("Built conditioning inputs: %s", inputs.summary())
    return inputs
