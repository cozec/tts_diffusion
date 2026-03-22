import torch
import torchaudio
import matplotlib.pyplot as plt
import os

import soundfile as sf

def load_wav(file_path, target_sr=22050):
    """
    Loads a .wav file and resamples it to the target sampling rate.
    Returns: waveform of shape (1, T) and the sampling rate.
    """
    import soundfile as sf
    waveform_np, sr = sf.read(file_path)
    waveform = torch.tensor(waveform_np).float()
    
    # Ensure shape is (channels, time)
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    elif waveform.dim() == 2 and waveform.shape[1] < waveform.shape[0]:
        waveform = waveform.transpose(0, 1)

    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)
    
    # Convert to mono if it's stereo
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
        
    return waveform, target_sr

def save_wav(waveform, file_path, sr=22050):
    """
    Saves a waveform to a .wav file.
    """
    # Normalize amplitude to prevent clipping
    waveform = waveform / torch.max(torch.abs(waveform))
    sf.write(file_path, waveform.squeeze().cpu().numpy(), sr)

def get_mel_spectrogram(waveform, sr=22050, n_mels=80, n_fft=1024, hop_length=256, win_length=1024):
    """
    Converts a waveform to a mel spectrogram.
    waveform shape: (B, 1, T) or (1, T)
    Returns mel_spec of shape (B, n_mels, T_mel)
    """
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min=0.0,
        f_max=sr / 2.0,
        power=1.0, # Energy instead of power for magnitude
        normalized=False
    ).to(waveform.device)
    
    amplitude_to_db = torchaudio.transforms.AmplitudeToDB()
    
    mel_spec = mel_transform(waveform)
    mel_db = amplitude_to_db(mel_spec)
    
    # Normalize slightly
    mel_db = torch.clamp((mel_db + 100) / 100, 0.0, 1.0)
    
    return mel_db

def plot_mel(mel_spec, save_path=None):
    """
    Visualizes a mel spectrogram and saves it if save_path is provided.
    mel_spec shape: (n_mels, T)
    """
    plt.figure(figsize=(10, 4))
    plt.imshow(mel_spec.cpu().numpy(), aspect='auto', origin='lower', cmap='viridis')
    plt.colorbar(format='%+2.0f dB')
    plt.title('Mel Spectrogram')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close()
