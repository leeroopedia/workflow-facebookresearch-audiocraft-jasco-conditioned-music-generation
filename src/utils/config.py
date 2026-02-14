"""Configuration loading and validation for JASCO generation."""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Model loading configuration."""
    name: str = "facebook/jasco-chords-drums-400M"
    device: Optional[str] = None
    chords_mapping_path: str = "assets/chord_to_index_mapping.pkl"


@dataclass
class GenerationConfig:
    """Generation hyperparameters for JASCO."""
    cfg_coef_all: float = 5.0
    cfg_coef_txt: float = 0.0
    use_sampling: bool = True
    top_k: int = 250
    top_p: float = 0.0
    temperature: float = 1.0
    duration: float = 10.0
    euler: bool = False
    euler_steps: int = 10
    ode_rtol: float = 1e-4
    ode_atol: float = 1e-4


@dataclass
class OutputConfig:
    """Output file configuration."""
    directory: str = "output"
    format: str = "wav"
    normalize: bool = True
    strategy: str = "loudness"
    loudness_headroom_db: float = 14.0
    sample_rate: int = 32000


@dataclass
class WorkflowConfig:
    """Top-level workflow configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def load_config(config_path: Optional[str] = None) -> WorkflowConfig:
    """Load configuration from a YAML file, falling back to defaults.

    Args:
        config_path: Path to YAML configuration file. If None, uses defaults.

    Returns:
        Populated WorkflowConfig instance.
    """
    default_cfg = OmegaConf.structured(WorkflowConfig)

    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            logger.warning("Config file %s not found, using defaults", config_path)
            return OmegaConf.to_object(default_cfg)

        file_cfg = OmegaConf.load(path)
        merged = OmegaConf.merge(default_cfg, file_cfg)
        logger.info("Loaded configuration from %s", config_path)
    else:
        merged = default_cfg
        logger.info("Using default configuration")

    return OmegaConf.to_object(merged)
