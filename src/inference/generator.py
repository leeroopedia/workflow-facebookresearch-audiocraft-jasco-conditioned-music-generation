"""JASCO music generation pipeline.

Orchestrates model loading, conditioning setup, flow matching generation,
and audio decoding into a single coherent interface.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch

from src.conditioning.builder import ConditioningInputs
from src.utils.config import GenerationConfig, WorkflowConfig

logger = logging.getLogger(__name__)


class JASCOGenerator:
    """High-level interface for JASCO conditioned music generation.

    Wraps the AudioCraft JASCO model with a simplified API that handles
    model loading, parameter configuration, and output saving.

    Example::

        generator = JASCOGenerator.from_config(config)
        audio = generator.generate(
            descriptions=["Upbeat jazz with piano and drums"],
            chords=[("C:maj7", 0.0), ("D:min7", 2.5), ("G:7", 5.0), ("C:maj7", 7.5)],
        )
        generator.save(audio, "jazz_output")
    """

    def __init__(self, model, config: WorkflowConfig):
        """Initialize the generator with a loaded model and configuration.

        Args:
            model: Loaded JASCO model instance.
            config: Workflow configuration.
        """
        self._model = model
        self._config = config
        self._sample_rate = model.sample_rate
        self._apply_generation_params()

    @classmethod
    def from_config(cls, config: WorkflowConfig) -> "JASCOGenerator":
        """Create a generator from a workflow configuration.

        Args:
            config: WorkflowConfig with model and generation settings.

        Returns:
            Initialized JASCOGenerator.
        """
        from src.models.loader import load_jasco_model

        model = load_jasco_model(
            model_name=config.model.name,
            device=config.model.device,
            chords_mapping_path=config.model.chords_mapping_path,
        )

        return cls(model=model, config=config)

    def _apply_generation_params(self) -> None:
        """Apply generation parameters from config to the model."""
        gen = self._config.generation
        self._model.set_generation_params(
            cfg_coef_all=gen.cfg_coef_all,
            cfg_coef_txt=gen.cfg_coef_txt,
            use_sampling=gen.use_sampling,
            top_k=gen.top_k,
            top_p=gen.top_p,
            temperature=gen.temperature,
            duration=gen.duration,
        )
        logger.info(
            "Generation params set: cfg_all=%.1f, cfg_txt=%.1f, duration=%.1fs",
            gen.cfg_coef_all, gen.cfg_coef_txt, gen.duration,
        )

    @property
    def sample_rate(self) -> int:
        """Model output sample rate."""
        return self._sample_rate

    @property
    def device(self) -> torch.device:
        """Device the model is loaded on."""
        return self._model.device

    def generate(
        self,
        descriptions: Optional[List[str]] = None,
        conditioning: Optional[ConditioningInputs] = None,
        chords: Optional[list] = None,
        drums_wav: Optional[torch.Tensor] = None,
        drums_sample_rate: int = 32000,
        melody_salience_matrix: Optional[torch.Tensor] = None,
        progress: bool = True,
    ) -> torch.Tensor:
        """Generate music with JASCO conditioning.

        Provide either a ConditioningInputs object or individual parameters.

        Args:
            descriptions: Text descriptions for generation.
            conditioning: Pre-built ConditioningInputs (overrides individual params).
            chords: Chord progression as list of (chord_name, onset_time) tuples.
            drums_wav: Drum audio tensor [B, C, T] or [C, T].
            drums_sample_rate: Sample rate of drums audio.
            melody_salience_matrix: Melody salience tensor [B, 53, T] or [53, T].
            progress: Show progress during generation.

        Returns:
            Generated audio tensor [B, C, T] at model sample rate.
        """
        if conditioning is not None:
            descriptions = conditioning.descriptions
            chords = conditioning.chords
            drums_wav = conditioning.drums_wav
            drums_sample_rate = conditioning.drums_sample_rate
            melody_salience_matrix = conditioning.melody_salience_matrix

        if descriptions is None:
            raise ValueError("descriptions must be provided either directly or via conditioning")

        logger.info(
            "Generating music for %d description(s): '%s'",
            len(descriptions),
            descriptions[0][:80],
        )

        audio = self._model.generate_music(
            descriptions=descriptions,
            chords=chords,
            drums_wav=drums_wav,
            drums_sample_rate=drums_sample_rate,
            melody_salience_matrix=melody_salience_matrix,
            progress=progress,
        )

        logger.info(
            "Generated audio: shape=%s, duration=%.2fs",
            list(audio.shape),
            audio.shape[-1] / self._sample_rate,
        )

        return audio

    def save(
        self,
        audio: torch.Tensor,
        stem_name: str,
        output_dir: Optional[str] = None,
        format: Optional[str] = None,
    ) -> Path:
        """Save generated audio to disk.

        Args:
            audio: Audio tensor [B, C, T] or [C, T].
            stem_name: Output filename stem (without extension).
            output_dir: Override output directory from config.
            format: Override output format from config.

        Returns:
            Path to the saved audio file.
        """
        from src.utils.audio_io import save_audio

        out_cfg = self._config.output
        return save_audio(
            wav=audio,
            stem_name=stem_name,
            sample_rate=self._sample_rate,
            output_dir=output_dir or out_cfg.directory,
            format=format or out_cfg.format,
            normalize=out_cfg.normalize,
            strategy=out_cfg.strategy,
            loudness_headroom_db=out_cfg.loudness_headroom_db,
        )
