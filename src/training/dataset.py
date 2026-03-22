import os
import torch
from torch.utils.data import Dataset
from utils.audio import load_wav, get_mel_spectrogram

class TTSDataset(Dataset):
    """
    A simple dataset to load a directory of .wav files for training the diffusion vocoder.
    In a full TTS system, this would load (text, wav) pairs.
    """
    def __init__(self, data_dir, segment_length=22050):
        self.data_dir = data_dir
        self.segment_length = segment_length # 1 second by default at 22050Hz
        
        # Load all .wav files in the directory
        self.audio_files = []
        if os.path.exists(data_dir):
            for f in os.listdir(data_dir):
                if f.endswith('.wav'):
                    self.audio_files.append(os.path.join(data_dir, f))
        else:
            print(f"Warning: Directory {data_dir} does not exist.")
            os.makedirs(data_dir, exist_ok=True)
        self.cache = {}
            
    def __len__(self):
        # If no files, return a fake length just to allow the script to run/test
        return len(self.audio_files) if len(self.audio_files) > 0 else 100

    def __getitem__(self, idx):
        if len(self.audio_files) == 0:
            # Return dummy data if no files are found (for testing/scaffolding)
            wav = torch.randn(1, self.segment_length)
            mel = get_mel_spectrogram(wav)
            return mel.squeeze(0), wav.squeeze(0)
            
        file_path = self.audio_files[idx]
        
        # In-memory caching for faster Mac training
        if idx not in self.cache:
            wav, sr = load_wav(file_path)
            self.cache[idx] = wav
        else:
            wav = self.cache[idx]
            
        # Padding or cropping to segment_length
        if wav.shape[1] > self.segment_length:
            max_start = wav.shape[1] - self.segment_length
            start = torch.randint(0, max_start + 1, (1,)).item()
            wav_segment = wav[:, start:start + self.segment_length]
        else:
            pad = self.segment_length - wav.shape[1]
            wav_segment = torch.nn.functional.pad(wav, (0, pad))
            
        # compute mel on the fly for the cropped segment
        # (MPS can efficiently do this if data loading is not blocked by disk IO)
        mel = get_mel_spectrogram(wav_segment)
        
        return mel.squeeze(0), wav_segment.squeeze(0)

def collate_fn(batch):
    mels, wavs = zip(*batch)
    mels = torch.stack(mels) # (B, n_mels, T_mel)
    wavs = torch.stack(wavs).unsqueeze(1) # (B, 1, T_wav)
    return mels, wavs
