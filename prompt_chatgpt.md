You are a senior ML engineer and researcher. Build a modular, research-quality Python project implementing a **Text-to-Speech (TTS) system with a diffusion-based vocoder**.

Goal
Implement a TTS pipeline where text is converted to mel-spectrograms and a **diffusion model generates waveform audio** from the mel input.

The project should be clean, modular, and suitable for experimentation and extension.

---

# System Overview

Pipeline:

text → phoneme/token encoder → mel-spectrogram predictor → diffusion vocoder → waveform

The focus is on the **diffusion vocoder**, but include a simple mel generator (can use pretrained or lightweight model).

---

# Requirements

## 1. Project Structure

Create a clean structure:

project/
│
├── configs/
├── data/
├── models/
│   ├── text_encoder.py
│   ├── mel_model.py
│   ├── diffusion.py
│   ├── vocoder.py
│
├── training/
│   ├── train_diffusion.py
│   ├── dataset.py
│
├── inference/
│   └── synthesize.py
│
├── utils/
│   ├── audio.py
│   ├── logger.py
│
└── main.py

---

## 2. Data Pipeline

* Use LJSpeech dataset (or similar small speech dataset)
* Preprocess:

  * normalize audio
  * compute mel-spectrograms
  * store pairs: (mel, waveform)
* Sampling rate: 22050 Hz
* Mel bins: 80

Implement Dataset class:

* returns mel + waveform
* supports batching

---

## 3. Diffusion Model (Core)

Implement a conditional diffusion model:

* Input: noisy waveform + mel-spectrogram condition
* Output: denoised waveform

Key components:

### Noise schedule

* linear or cosine schedule

### Forward process

q(x_t | x_0)

### Reverse process

predict noise ε

### Model architecture

* 1D UNet or WaveNet-style model
* condition on mel-spectrogram via:

  * concatenation OR
  * cross-attention (preferred if possible)

---

## 4. Training Loop

Implement:

* noise sampling
* timestep sampling
* MSE loss between predicted noise and true noise

Pseudo:

for each batch:
sample t
add noise to waveform
predict noise
compute loss
backprop

Include:

* checkpoint saving
* logging loss
* GPU support

---

## 5. Inference

Implement waveform generation:

* start from Gaussian noise
* iteratively denoise using reverse diffusion
* condition on mel-spectrogram

Allow:

* configurable number of diffusion steps
* temperature control

---

## 6. Mel Generator

Keep simple:

Option A (preferred):

* load pretrained Tacotron2 or FastSpeech2

Option B:

* implement lightweight mel predictor from text (basic)

---

## 7. Audio Output

* Save generated waveform to .wav
* Provide helper to listen to output
* Normalize amplitude

---

## 8. Evaluation

Implement:

* basic objective metrics:

  * L1 / L2 waveform error
* optional:

  * mel reconstruction error

Also log:

* training loss curve
* sample audio outputs per epoch

---

## 9. Experiments (Important)

Add at least one experiment:

Compare:

* diffusion steps = 50, 100, 200

Evaluate:

* audio quality (subjective)
* generation speed

---

## 10. Code Quality

* Use PyTorch
* Modular design
* Clear comments explaining:

  * diffusion math
  * conditioning
* Avoid monolithic scripts

---

## 11. Optional Enhancements (if time)

* Add pitch / energy conditioning
* Add classifier-free guidance
* Add fast sampling (DDIM)

---

# Deliverables

1. Complete runnable codebase
2. README including:

   * architecture diagram
   * how to train
   * how to run inference
3. Example generated audio files
4. Short explanation of diffusion model used

---

# Important Notes

* Prioritize clarity over excessive complexity
* Keep training feasible on a single GPU
* Ensure inference produces audible speech (even if not perfect)

---

# Output Format

Return:

1. Full project code (multiple files)
2. README
3. Example usage commands

Do NOT return a single script. Build a proper project.
