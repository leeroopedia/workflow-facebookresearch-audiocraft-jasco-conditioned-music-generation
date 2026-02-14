"""Drum audio loading and preparation for JASCO conditioning.

JASCO can condition generation on drum patterns provided as audio waveforms.
The DrumsConditioner internally uses Demucs for stem separation and EnCodec
for latent encoding, then applies temporal blurring.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)


def load_drums_audio(
    path: str,
    target_sample_rate: int = 32000,
    segment_duration: float = 10.0,
) -> Tuple[torch.Tensor, int]:
    """Load a drum audio file and prepare it for JASCO conditioning.

    The audio is loaded, resampled to the target sample rate, and trimmed or
    padded to match the generation segment duration.

    Args:
        path: Path to the drum audio file (wav, mp3, etc.).
        target_sample_rate: Target sample rate (must match model: 32000 Hz).
        segment_duration: Target duration in seconds.

    Returns:
        Tuple of (drums_tensor [1, C, T], sample_rate).
    """
    import torchaudio

    audio_path = Path(path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Drum audio file not found: {path}")

    wav, sr = torchaudio.load(str(audio_path))
    logger.info("Loaded drum audio: %s (sr=%d, duration=%.2fs)", audio_path.name, sr, wav.shape[1] / sr)

    # Resample if needed
    if sr != target_sample_rate:
        resampler = torchaudio.transforms.Resample(sr, target_sample_rate)
        wav = resampler(wav)

    # Convert to mono if stereo
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    # Trim or pad to target duration
    target_samples = int(segment_duration * target_sample_rate)
    if wav.shape[1] > target_samples:
        wav = wav[:, :target_samples]
        logger.info("Trimmed drum audio to %.1fs", segment_duration)
    elif wav.shape[1] < target_samples:
        padding = target_samples - wav.shape[1]
        wav = torch.nn.functional.pad(wav, (0, padding))
        logger.info("Padded drum audio to %.1fs", segment_duration)

    # Add batch dimension: [1, C, T]
    wav = wav.unsqueeze(0)

    return wav, target_sample_rate
