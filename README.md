# JASCO Conditioned Music Generation

> Generate music with fine-grained temporal control using text, chord progressions, drum patterns, and melody conditioning via Facebook Research's JASCO model.

## Overview

### What is this?

JASCO (Joint Audio and Symbolic Conditioning) is a music generation model that lets you create music by combining a text description with specific musical structure: chord progressions, drum patterns, and melody contours. Unlike text-only music generators, JASCO gives you precise control over the harmonic and rhythmic structure of the output.

### Why use this?

Text descriptions alone are limited when you need specific musical structure. Saying "play a C major chord at the start, then switch to A minor" is hard to express in natural language with the precision a musician needs. JASCO solves this by accepting symbolic music inputs (chords, drums, melody) alongside text, producing audio that follows both the described style and the specified structure.

### When to use this?

Use this workflow when you need to generate music with control over:
- **Harmonic structure** - specific chord progressions at specific times
- **Rhythmic patterns** - conditioning on existing drum tracks
- **Melodic contour** - guiding the melody via salience maps
- **Style + structure** - combining text descriptions with any of the above

**Example use cases:**
- Generate backing tracks that follow a specific chord progression
- Create variations of a song while preserving its harmonic structure
- Produce music beds for video that match a given rhythmic pattern
- Prototype compositions by specifying chords and describing the desired instrumentation

---

## Quick Start

### Prerequisites

- Python 3.9+
- PyTorch 2.1+ with CUDA support (GPU recommended, CPU works but is slow)
- ~2GB disk space for model weights (downloaded automatically on first run)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-facebookresearch-audiocraft-jasco-conditioned-music-generation.git
cd workflow-facebookresearch-audiocraft-jasco-conditioned-music-generation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Text-only generation
python scripts/generate.py --description "Upbeat jazz with piano and light drums"

# Text + chord progression
python scripts/generate.py \
    --description "Warm acoustic guitar ballad" \
    --chords "(C, 0.0), (Am, 2.5), (F, 5.0), (G, 7.5)"

# Using a built-in chord preset
python scripts/generate.py \
    --description "Classical orchestral piece with strings" \
    --chord-preset classical_I_vi_IV_V
```

Output is saved to `output/` by default as a WAV file.

---

## Project Structure

```
workflow-facebookresearch-audiocraft-jasco-conditioned-music-generation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default generation parameters
├── src/
│   ├── __init__.py
│   ├── conditioning/             # Input preparation
│   │   ├── __init__.py
│   │   ├── chords.py             # Chord parsing and presets
│   │   ├── drums.py              # Drum audio loading
│   │   └── builder.py            # Combines all conditioning inputs
│   ├── inference/                # Generation pipeline
│   │   ├── __init__.py
│   │   └── generator.py          # Main JASCOGenerator class
│   ├── models/                   # Model loading
│   │   ├── __init__.py
│   │   └── loader.py             # JASCO model loader
│   └── utils/                    # Shared utilities
│       ├── __init__.py
│       ├── audio_io.py           # Audio read/write
│       └── config.py             # YAML config loading
├── scripts/
│   ├── generate.py               # Single generation entry point
│   ├── batch_generate.py         # Batch generation from JSON
│   └── list_models.py            # List available models/presets
└── examples/
    └── batch_jobs.json           # Example batch generation spec
```

**Why this structure?** This is an inference workflow, so the code is organized around the generation pipeline: conditioning preparation feeds into the generator, which wraps model loading and output saving. The `scripts/` directory provides CLI entry points, while `src/` contains reusable modules that can be imported independently.

---

## Configuration

All parameters can be set via `config/default.yaml` or overridden with CLI flags.

### Key Parameters

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `model.name` | `--model` | `facebook/jasco-chords-drums-400M` | HuggingFace model ID |
| `model.device` | `--device` | Auto-detect | `cuda` or `cpu` |
| `generation.cfg_coef_all` | `--cfg-coef-all` | `5.0` | Multi-source CFG strength |
| `generation.cfg_coef_txt` | `--cfg-coef-txt` | `0.0` | Text-only CFG strength |
| `generation.duration` | — | `10.0` | Output duration in seconds |
| `output.format` | `--format` | `wav` | Output format (wav/mp3/ogg/flac) |
| `output.directory` | `--output-dir` | `output/` | Where to save files |

### Classifier-Free Guidance

JASCO uses multi-source classifier-free guidance (CFG) with two coefficients:

- **`cfg_coef_all`** controls how strongly the model follows *all* conditions (text + chords + drums + melody). Higher values produce audio more closely matching the conditions but may reduce diversity. Recommended range: 1.0-8.0.
- **`cfg_coef_txt`** controls additional text-only guidance. When using symbolic conditions (chords, drums), set this to 0.0 to let symbolic conditions dominate. For text-only generation, try 2.0-5.0.

---

## Detailed Usage

### Text + Chords Generation

Chord progressions are specified as `(chord_name, onset_time_seconds)` tuples:

```bash
python scripts/generate.py \
    --description "Melancholic piano piece in a minor key" \
    --chords "(A:min, 0.0), (F, 2.5), (C, 5.0), (G, 7.5)"
```

Chord names follow standard notation. Common formats:
- Major: `C`, `D`, `E:maj`, `F#`
- Minor: `Am`, `A:min`, `D:min7`
- Seventh: `G:7`, `C:maj7`, `D:min7`

**Available presets** (use `--chord-preset`):
- `pop_I_V_vi_IV` — C → G → Am → F
- `jazz_ii_V_I` — Dm7 → G7 → Cmaj7 → Cmaj7
- `rock_I_IV_V` — E → A → B → E
- `blues_12bar_short` — A → D → A → E
- `classical_I_vi_IV_V` — C → Am → F → G

### Text + Drums Conditioning

Provide a drum audio file to condition the rhythmic pattern:

```bash
python scripts/generate.py \
    --description "Funky bass and guitar with tight drums" \
    --drums-path path/to/drums.wav
```

The drum audio is automatically processed through Demucs stem separation and encoded into latent features. The input can be a full mix (drums will be extracted) or isolated drums.

### Text + Chords + Drums

Combine multiple conditions:

```bash
python scripts/generate.py \
    --description "Smooth R&B with electric piano" \
    --chords "(F:min7, 0.0), (Bb:7, 2.5), (Eb:maj7, 5.0), (Ab:maj7, 7.5)" \
    --drums-path path/to/drums.wav
```

### Batch Generation

Generate multiple tracks from a JSON specification:

```bash
python scripts/batch_generate.py --jobs examples/batch_jobs.json --output-dir output/batch
```

See `examples/batch_jobs.json` for the expected format.

### Choosing a Model

```bash
# List available models
python scripts/list_models.py
```

| Model | Parameters | Conditions | Duration |
|-------|-----------|------------|----------|
| `facebook/jasco-chords-drums-400M` | 400M | text, chords, drums | 10s |
| `facebook/jasco-chords-drums-1B` | 1B | text, chords, drums | 10s |
| `facebook/jasco-chords-drums-melody-400M` | 400M | text, chords, drums, melody | 10s |
| `facebook/jasco-chords-drums-melody-1B` | 1B | text, chords, drums, melody | 10s |

Use the melody-capable models if you need melody salience conditioning:

```bash
python scripts/generate.py \
    --model facebook/jasco-chords-drums-melody-400M \
    --description "Orchestral piece with soaring melody"
```

### Python API

```python
from src.inference.generator import JASCOGenerator
from src.conditioning.builder import build_conditioning_inputs
from src.utils.config import load_config

config = load_config("config/default.yaml")
generator = JASCOGenerator.from_config(config)

conditioning = build_conditioning_inputs(
    descriptions=["Upbeat pop with synth and acoustic guitar"],
    chord_preset="pop_I_V_vi_IV",
)

audio = generator.generate(conditioning=conditioning)
generator.save(audio, "my_track")
```

---

## How It Works

JASCO uses **flow matching** over EnCodec latent representations, which differs from autoregressive models like MusicGen:

1. **Conditioning preparation**: Text is encoded via T5, chords are mapped to per-frame embeddings, drums are encoded through Demucs + EnCodec + temporal blurring, and melody is projected from salience features.

2. **Flow matching generation**: Starting from random noise in the latent space, the model iteratively refines the sample by predicting a vector field that transports noise toward the target distribution, guided by all conditioning signals via multi-source classifier-free guidance.

3. **Audio decoding**: The resulting continuous latent representation is decoded to a 32 kHz waveform by the EnCodec decoder, then saved with loudness normalization.

---

## References

- [JASCO Paper (arXiv:2406.10970)](https://arxiv.org/abs/2406.10970)
- [AudioCraft Repository](https://github.com/facebookresearch/audiocraft)
- [AudioCraft Documentation](https://facebookresearch.github.io/audiocraft/)
- [EnCodec: High Fidelity Neural Audio Compression](https://arxiv.org/abs/2210.13438)

---

## License

This workflow follows the licensing of the underlying [AudioCraft](https://github.com/facebookresearch/audiocraft) library by Facebook Research. See the original repository for license details.
