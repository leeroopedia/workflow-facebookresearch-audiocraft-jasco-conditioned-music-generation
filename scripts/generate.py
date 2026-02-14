#!/usr/bin/env python3
"""Generate music using JASCO with text, chord, drum, and melody conditioning.

Usage:
    # Text-only generation
    python scripts/generate.py --description "Upbeat jazz with piano and drums"

    # Text + chord conditioning
    python scripts/generate.py \\
        --description "Warm acoustic guitar ballad" \\
        --chords "(C, 0.0), (Am, 2.5), (F, 5.0), (G, 7.5)"

    # Using a chord preset
    python scripts/generate.py \\
        --description "Classical orchestral piece" \\
        --chord-preset classical_I_vi_IV_V

    # Text + chords + drums
    python scripts/generate.py \\
        --description "Energetic rock song" \\
        --chords "(E, 0.0), (A, 2.5), (B, 5.0), (E, 7.5)" \\
        --drums-path path/to/drums.wav

    # Custom config
    python scripts/generate.py \\
        --config config/default.yaml \\
        --description "Lo-fi beats" \\
        --output-name lofi_track
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.conditioning.builder import build_conditioning_inputs
from src.conditioning.chords import EXAMPLE_CHORD_PROGRESSIONS
from src.inference.generator import JASCOGenerator
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required
    parser.add_argument(
        "--description", "-d",
        type=str,
        required=True,
        help="Text description of the music to generate.",
    )

    # Conditioning inputs
    parser.add_argument(
        "--chords", "-c",
        type=str,
        default=None,
        help='Chord progression string, e.g. "(C, 0.0), (G, 2.5), (Am, 5.0), (F, 7.5)"',
    )
    parser.add_argument(
        "--chord-preset",
        type=str,
        default=None,
        choices=list(EXAMPLE_CHORD_PROGRESSIONS.keys()),
        help="Use a preset chord progression.",
    )
    parser.add_argument(
        "--drums-path",
        type=str,
        default=None,
        help="Path to drum audio file for conditioning.",
    )

    # Configuration
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override model name (e.g. facebook/jasco-chords-drums-400M).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda, cpu). Auto-detects if not set.",
    )

    # Generation parameters
    parser.add_argument(
        "--cfg-coef-all",
        type=float,
        default=None,
        help="Multi-source CFG coefficient (default: 5.0).",
    )
    parser.add_argument(
        "--cfg-coef-txt",
        type=float,
        default=None,
        help="Text-only CFG coefficient (default: 0.0).",
    )

    # Output
    parser.add_argument(
        "--output-name", "-o",
        type=str,
        default="jasco_output",
        help="Output filename stem (default: jasco_output).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: output/).",
    )
    parser.add_argument(
        "--format",
        type=str,
        default=None,
        choices=["wav", "mp3", "ogg", "flac"],
        help="Output audio format (default: wav).",
    )

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Apply CLI overrides
    if args.model:
        config.model.name = args.model
    if args.device:
        config.model.device = args.device
    if args.cfg_coef_all is not None:
        config.generation.cfg_coef_all = args.cfg_coef_all
    if args.cfg_coef_txt is not None:
        config.generation.cfg_coef_txt = args.cfg_coef_txt
    if args.output_dir:
        config.output.directory = args.output_dir
    if args.format:
        config.output.format = args.format

    # Build conditioning inputs
    conditioning = build_conditioning_inputs(
        descriptions=[args.description],
        chords=args.chords,
        chord_preset=args.chord_preset,
        drums_path=args.drums_path,
        segment_duration=config.generation.duration,
    )

    # Initialize generator
    logger.info("Initializing JASCO generator...")
    generator = JASCOGenerator.from_config(config)

    # Generate
    logger.info("Starting generation...")
    audio = generator.generate(conditioning=conditioning)

    # Save output
    output_path = generator.save(audio, args.output_name)
    logger.info("Generation complete! Output saved to: %s", output_path)


if __name__ == "__main__":
    main()
