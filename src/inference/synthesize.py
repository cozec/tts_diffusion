import os
import torch
import yaml
from models.vocoder import UNet1D
from models.diffusion import GaussianDiffusion
from models.mel_model import DummyMelModel
from models.text_encoder import SimpleTextEncoder
from utils.audio import save_wav

def load_models(config, ckpt_path, device):
    unet = UNet1D(
        in_channels=1, 
        dim=config['model']['unet_dim'], 
        dim_mults=config['model']['unet_dim_mults']
    ).to(device)
    
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        unet.load_state_dict(ckpt['model_state_dict'])
        print(f"Loaded checkpoint from {ckpt_path}")
    else:
        print(f"Warning: Checkpoint not found at {ckpt_path}. Using untrained weights.")

    diffusion = GaussianDiffusion(
        unet,
        num_timesteps=config['diffusion']['timesteps'],
        schedule=config['diffusion']['schedule']
    ).to(device)
    diffusion.eval()
    
    # Text encoder and dummy mel model
    text_encoder = SimpleTextEncoder()
    mel_model = DummyMelModel(n_mels=config['data']['n_mels']).to(device)
    mel_model.eval()
    
    return text_encoder, mel_model, diffusion

def synthesize(text, config_path="configs/default.yaml", ckpt_path="checkpoints/diffusion_epoch_10.pt", output_path="output.wav"):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    encoder, mel_model, diffusion = load_models(config, ckpt_path, device)
    
    print(f"Synthesizing: '{text}'")
    
    # 1. Text to tokens
    tokens = encoder.encode(text)
    tokens_tensor = torch.tensor([tokens], dtype=torch.long).to(device)
    
    # 2. Tokens to mel
    with torch.no_grad():
        mel = mel_model(tokens_tensor) # (1, 80, T_mel)
        
        # Calculate target waveform shape
        sr = config['data']['sample_rate']
        hop_length = config['data']['hop_length']
        T_wav = mel.shape[-1] * hop_length
        wav_shape = (1, 1, T_wav)
        
        print(f"Conditioning Mel shape: {mel.shape}, target Wav shape: {wav_shape}")
        
        # 3. Mel to waveform via Diffusion
        generated_wav = diffusion(shape=wav_shape, cond=mel, device=device)
        generated_wav = generated_wav.squeeze(0).squeeze(0) # (T_wav,)
        
    # 4. Save output
    save_wav(generated_wav.cpu(), output_path, sr=sr)
    print(f"Saved generated audio to: {output_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, default="Hello world, this is a test.")
    parser.add_argument("--ckpt", type=str, default="checkpoints/diffusion_epoch_10.pt")
    parser.add_argument("--output", type=str, default="output.wav")
    args = parser.parse_args()
    
    synthesize(args.text, ckpt_path=args.ckpt, output_path=args.output)
