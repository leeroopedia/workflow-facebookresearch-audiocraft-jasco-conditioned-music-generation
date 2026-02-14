"""JASCO model loading utilities."""

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

AVAILABLE_MODELS = {
    "facebook/jasco-chords-drums-400M": {
        "description": "400M parameter model with chords + drums conditioning",
        "conditions": ["text", "chords", "drums"],
        "duration": 10.0,
    },
    "facebook/jasco-chords-drums-1B": {
        "description": "1B parameter model with chords + drums conditioning",
        "conditions": ["text", "chords", "drums"],
        "duration": 10.0,
    },
    "facebook/jasco-chords-drums-melody-400M": {
        "description": "400M parameter model with chords + drums + melody conditioning",
        "conditions": ["text", "chords", "drums", "melody"],
        "duration": 10.0,
    },
    "facebook/jasco-chords-drums-melody-1B": {
        "description": "1B parameter model with chords + drums + melody conditioning",
        "conditions": ["text", "chords", "drums", "melody"],
        "duration": 10.0,
    },
}


def load_jasco_model(
    model_name: str = "facebook/jasco-chords-drums-400M",
    device: Optional[str] = None,
    chords_mapping_path: str = "assets/chord_to_index_mapping.pkl",
):
    """Load a pretrained JASCO model.

    This loads both the flow matching language model and the EnCodec compression
    model from the HuggingFace Hub.

    Args:
        model_name: HuggingFace model identifier. See AVAILABLE_MODELS for options.
        device: Target device (e.g. 'cuda', 'cpu'). Auto-detects if None.
        chords_mapping_path: Path to the chord-to-index mapping pickle file.

    Returns:
        Loaded JASCO model instance ready for generation.

    Raises:
        ValueError: If model_name is not recognized.
    """
    from audiocraft.models.jasco import JASCO

    if model_name not in AVAILABLE_MODELS:
        logger.warning(
            "Model '%s' not in known models. Attempting to load anyway. "
            "Known models: %s",
            model_name,
            list(AVAILABLE_MODELS.keys()),
        )

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Loading JASCO model: %s on device: %s", model_name, device)

    model = JASCO.get_pretrained(
        name=model_name,
        device=device,
        chords_mapping_path=chords_mapping_path,
    )

    model_info = AVAILABLE_MODELS.get(model_name, {})
    supported = model_info.get("conditions", ["text", "chords", "drums"])
    logger.info(
        "Model loaded. Supported conditions: %s, Duration: %.1fs",
        supported,
        model_info.get("duration", 10.0),
    )

    return model
