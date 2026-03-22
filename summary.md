# Project Summary: tts_diffusion

## Overview
This project implements a Text-to-Speech (TTS) system using a diffusion-based vocoder. It handles the generation of mel-spectrograms from text and subsequently the synthesis of waveform audio from those mel-spectrograms using a diffusion model.

## Project Structure
- `src/`: Contains all source code.
    - `models/`: Diffusion model and vocoder architectures.
    - `training/`: Training loops for the diffusion model.
    - `utils/`: Data processing and audio utilities.
    - `configs/`: Model and training configurations.
    - `inference/`: Scripts for generating audio from text.
- `data/`: (Excluded from git) Training and evaluation data.
- `checkpoints/`: (Excluded from git) Model checkpoints.
- `logs/`: (Excluded from git) Training logs.

## Performance Metrics
(Placeholder for actual performance metrics once testing is completed)
- Mel Reconstruction Loss: TBD
- Frechet Audio Distance (FAD): TBD
- Mean Opinion Score (MOS): TBD
