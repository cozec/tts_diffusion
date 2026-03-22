import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.vocoder import UNet1D
from models.diffusion import GaussianDiffusion
from training.dataset import TTSDataset, collate_fn
from utils.logger import Logger

def train(config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Init Models
    unet = UNet1D(
        in_channels=1, 
        dim=config['model']['unet_dim'], 
        dim_mults=config['model']['unet_dim_mults'],
        out_channels=1
    ).to(device)
    
    diffusion = GaussianDiffusion(
        unet,
        num_timesteps=config['diffusion']['timesteps'],
        schedule=config['diffusion']['schedule']
    ).to(device)
    
    # Dataset
    data_dir = config['data']['train_dir']
    segment_length = config['data']['segment_length']
    dataset = TTSDataset(data_dir=data_dir, segment_length=segment_length)
    
    dataloader = DataLoader(
        dataset, 
        batch_size=config['training']['batch_size'], 
        shuffle=True, 
        collate_fn=collate_fn,
        num_workers=config['training'].get('num_workers', 2)
    )
    
    # Optimizer
    optimizer = optim.Adam(diffusion.parameters(), lr=config['training']['lr'])
    
    # Logger
    logger = Logger(log_dir=config['training']['log_dir'])
    
    epochs = config['training']['epochs']
    ckpt_dir = config['training']['ckpt_dir']
    os.makedirs(ckpt_dir, exist_ok=True)
    
    logger.info("Starting Training...")
    global_step = 0
    
    for epoch in range(1, epochs + 1):
        diffusion.train()
        epoch_loss = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{epochs}")
        for batch_idx, (mels, wavs) in enumerate(pbar):
            mels = mels.to(device)
            wavs = wavs.to(device)
            
            # Sample random timesteps
            b = wavs.shape[0]
            t = torch.randint(0, diffusion.num_timesteps, (b,), device=device).long()
            
            optimizer.zero_grad()
            
            # Forward + Loss
            loss = diffusion.p_losses(wavs, t, cond=mels)
            loss.backward()
            
            # Optional gradient clip
            torch.nn.utils.clip_grad_norm_(diffusion.parameters(), 1.0)
            
            optimizer.step()
            
            epoch_loss += loss.item()
            global_step += 1
            
            pbar.set_postfix({'loss': loss.item()})
            logger.log_scalar('Train/Loss', loss.item(), global_step)
            
        avg_loss = epoch_loss / len(dataloader)
        logger.info(f"Epoch {epoch} complete | Avg Loss: {avg_loss:.4f}")
        
        # Save checkpoint
        if epoch % config['training']['save_interval'] == 0:
            ckpt_path = os.path.join(ckpt_dir, f"diffusion_epoch_{epoch}.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': unet.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, ckpt_path)
            logger.info(f"Saved checkpoint: {ckpt_path}")
            
    logger.close()
    print("Training finished.")

if __name__ == "__main__":
    import yaml
    with open("configs/default.yaml", "r") as f:
        config = yaml.safe_load(f)
    train(config)
