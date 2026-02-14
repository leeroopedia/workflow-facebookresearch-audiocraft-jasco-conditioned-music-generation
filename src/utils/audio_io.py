"""Audio I/O utilities for loading and saving audio files."""

import logging
from pathlib import Path
from typing import Optional, Tuple

import torch
import torchaudio

logger = logging.getLogger(__name__)


def load_audio(
    path: str,
    target_sample_rate: int = 32000,
    target_channels: int = 1,
) -> Tuple[torch.Tensor, int]:
    """Load an audio file and resample/convert channels as needed.

    Args:
        path: Path to the audio file.
        target_sample_rate: Desired sample rate.
        target_channels: Desired number of channels (1=mono, 2=stereo).

    Returns:
        Tuple of (audio_tensor [C, T], sample_rate).
    """
    audio_path = Path(path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    wav, sr = torchaudio.load(str(audio_path))
    logger.info(
        "Loaded audio: %s (channels=%d, samples=%d, sr=%d)",
        audio_path.name, wav.shape[0], wav.shape[1], sr,
    )

    # Resample if needed
    if sr != target_sample_rate:
        resampler = torchaudio.transforms.Resample(sr, target_sample_rate)
        wav = resampler(wav)
        logger.info("Resampled from %d to %d Hz", sr, target_sample_rate)

    # Convert channels
    if wav.shape[0] > target_channels:
        wav = wav[:target_channels]
    elif wav.shape[0] < target_channels:
        wav = wav.repeat(target_channels, 1)

    return wav, target_sample_rate


def save_audio(
    wav: torch.Tensor,
    stem_name: str,
    sample_rate: int = 32000,
    output_dir: str = "output",
    format: str = "wav",
    normalize: bool = True,
    strategy: str = "loudness",
    loudness_headroom_db: float = 14.0,
) -> Path:
    """Save audio tensor to file using AudioCraft's audio_write.

    Args:
        wav: Audio tensor of shape [C, T] or [B, C, T].
        stem_name: Output filename stem (without extension).
        sample_rate: Audio sample rate.
        output_dir: Directory to save output files.
        format: Output format (wav, mp3, ogg, flac).
        normalize: Whether to apply loudness normalization.
        strategy: Normalization strategy (peak, rms, clip, loudness).
        loudness_headroom_db: Headroom in dB for loudness normalization.

    Returns:
        Path to the saved audio file.
    """
    from audiocraft.data.audio import audio_write

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / stem_name

    # Handle batched tensors - save each sample
    if wav.dim() == 3:
        paths = []
        for i in range(wav.shape[0]):
            sample_stem = f"{stem_name}_{i}" if wav.shape[0] > 1 else stem_name
            p = audio_write(
                out_dir / sample_stem,
                wav[i],
                sample_rate,
                format=format,
                normalize=normalize,
                strategy=strategy,
                loudness_headroom_db=loudness_headroom_db,
            )
            paths.append(p)
            logger.info("Saved audio: %s", p)
        return paths[0] if len(paths) == 1 else paths
    else:
        result_path = audio_write(
            out_path,
            wav,
            sample_rate,
            format=format,
            normalize=normalize,
            strategy=strategy,
            loudness_headroom_db=loudness_headroom_db,
        )
        logger.info("Saved audio: %s", result_path)
        return result_path
