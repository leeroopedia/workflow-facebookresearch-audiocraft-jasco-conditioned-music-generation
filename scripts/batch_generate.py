#!/usr/bin/env python3
"""Batch generate music from a JSON specification file.

The JSON file should contain a list of generation jobs, each with a
description and optional conditioning parameters.

Usage:
    python scripts/batch_generate.py --jobs examples/batch_jobs.json
    python scripts/batch_generate.py --jobs examples/batch_jobs.json --output-dir output/batch

Example JSON format:
    [
        {
            "name": "jazz_piece",
            "description": "Smooth jazz with piano and saxophone",
            "chords": [["C:maj7", 0.0], ["D:min7", 2.5], ["G:7", 5.0], ["C:maj7", 7.5]]
        },
        {
            "name": "rock_track",
            "description": "Energetic rock with distorted guitars",
            "chord_preset": "rock_I_IV_V"
        }
    ]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.conditioning.builder import build_conditioning_inputs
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
    parser.add_argument(
        "--jobs",
        type=str,
        required=True,
        help="Path to JSON file with generation jobs.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/batch",
        help="Output directory for generated audio.",
    )
    args = parser.parse_args()

    # Load config and jobs
    config = load_config(args.config)
    config.output.directory = args.output_dir

    jobs_path = Path(args.jobs)
    if not jobs_path.exists():
        logger.error("Jobs file not found: %s", args.jobs)
        sys.exit(1)

    with open(jobs_path) as f:
        jobs = json.load(f)

    logger.info("Loaded %d generation jobs from %s", len(jobs), args.jobs)

    # Initialize generator once (model loading is expensive)
    generator = JASCOGenerator.from_config(config)

    # Process each job
    for i, job in enumerate(jobs):
        name = job.get("name", f"output_{i:03d}")
        description = job["description"]

        # Parse chords from JSON format
        chords_str = None
        chord_preset = job.get("chord_preset")
        raw_chords = job.get("chords")
        if raw_chords is not None:
            # Convert [[chord, time], ...] to [(chord, time), ...]
            chords_list = [(c, float(t)) for c, t in raw_chords]
        else:
            chords_list = None

        logger.info("[%d/%d] Generating: %s - '%s'", i + 1, len(jobs), name, description[:60])

        conditioning = build_conditioning_inputs(
            descriptions=[description],
            chords=None,
            chord_preset=chord_preset,
            drums_path=job.get("drums_path"),
            segment_duration=config.generation.duration,
        )
        # Override chords if provided as list
        if chords_list is not None:
            conditioning.chords = chords_list

        audio = generator.generate(conditioning=conditioning, progress=False)
        output_path = generator.save(audio, name)
        logger.info("[%d/%d] Saved: %s", i + 1, len(jobs), output_path)

    logger.info("Batch generation complete. %d files saved to %s", len(jobs), args.output_dir)


if __name__ == "__main__":
    main()
