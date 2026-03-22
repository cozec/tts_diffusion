# TTS Diffusion Project

A modular, research-quality PyTorch implementation of a Text-to-Speech (TTS) system using a diffusion-based vocoder.

## Architecture

The system converts input text into high-fidelity audio via a two-stage pipeline:

```mermaid
graph LR
A[Text] --> B(Text Encoder)
B --> C(Mel Predictor)
C -->|Mel Spectrogram| D(Diffusion Vocoder)
E[Gaussian Noise] -->|Reverse Diffusion| D
D --> F[Waveform Audio]
```

### Key Components

*   **Text Encoder**: Processes input strings to character/phoneme tokens.
*   **Mel Predictor**: Maps text tokens to intermediate acoustic features (mel-spectrograms).
*   **Diffusion Vocoder (Core)**: A 1D UNet conditioned on mel-spectrograms that iteratively denoises a Gaussian signal into a coherent audio waveform, predicting the noise $\epsilon$ at each diffusion timestep $t$.

## Setup

1.  **Clone the repository.**
2.  **Create a virtual environment and install dependencies:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### 1. Data Preparation
Place `.wav` audio files into `data/wavs`. The default sampling rate is `22050Hz`. 
If you simply want to test the loop, leave it empty; the dataset handles missing files gracefully by generating dummy noise.

### 2. Training
Trigger the diffusion model training using the main CLI:

```bash
python src/main.py train --config src/configs/default.yaml
```

The script will automatically track metrics with TensorBoard in the `logs/` directory and save checkpoints in `checkpoints/`.

### 3. Inference (Synthesis)
Generate audio by reversing the diffusion process from pure noise:

```bash
python src/main.py synthesize --text "Hello world" --ckpt checkpoints/diffusion_epoch_10.pt --output generated.wav
```

You can view configurations in `configs/default.yaml` to experiment with the number of diffusion `timesteps`, learning rates, and UNet dimensions.

## Experiments
You can try changing `timesteps` in the `configs/default.yaml` under `diffusion` to compare visual output and audio quality via `50`, `100`, or `200` steps.
