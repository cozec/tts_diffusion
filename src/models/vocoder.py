import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim, dropout=0.1):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )
        # Condition MLP: Mel spect factor mapped to channel dim
        self.cond_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Conv1d(80, out_channels, 1)
        )
        
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU()
        )
        
        self.block2 = nn.Sequential(
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU()
        )
        
        if in_channels != out_channels:
            self.res_conv = nn.Conv1d(in_channels, out_channels, 1)
        else:
            self.res_conv = nn.Identity()

    def forward(self, x, t, cond):
        h = self.block1(x)
        
        # Add time embedding
        time_emb = self.time_mlp(t).unsqueeze(-1)
        h = h + time_emb
        
        # Add mel conditioning
        if cond is not None:
            cond_emb = self.cond_mlp(cond)
            # Ensure cond temporal dimension matches h
            if cond_emb.shape[-1] != h.shape[-1]:
                cond_emb = F.interpolate(cond_emb, size=h.shape[-1], mode='linear', align_corners=False)
            h = h + cond_emb
            
        h = self.block2(h)
        return h + self.res_conv(x)

class Downsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, 3, stride=2, padding=1)
        
    def forward(self, x):
        return self.conv(x)

class Upsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.ConvTranspose1d(in_channels, out_channels, 4, stride=2, padding=1)
        
    def forward(self, x):
        return self.conv(x)

class UNet1D(nn.Module):
    """
    1D UNet for waveform generation, conditioned on Mel-Spectrogram and Timestep.
    """
    def __init__(self, in_channels=1, dim=64, dim_mults=(1, 2, 4, 8), time_emb_dim=256, out_channels=1):
        super().__init__()
        
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(dim),
            nn.Linear(dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )
        
        self.init_conv = nn.Conv1d(in_channels, dim, 7, padding=3)
        
        dims = [dim, *[dim * m for m in dim_mults]]
        in_out = list(zip(dims[:-1], dims[1:]))
        
        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)
        
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)
            self.downs.append(nn.ModuleList([
                ResidualBlock(dim_in, dim_in, time_emb_dim=time_emb_dim),
                ResidualBlock(dim_in, dim_in, time_emb_dim=time_emb_dim),
                Downsample(dim_in, dim_out) if not is_last else nn.Conv1d(dim_in, dim_out, 3, padding=1)
            ]))
            
        mid_dim = dims[-1]
        self.mid_block1 = ResidualBlock(mid_dim, mid_dim, time_emb_dim=time_emb_dim)
        self.mid_block2 = ResidualBlock(mid_dim, mid_dim, time_emb_dim=time_emb_dim)
        
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)
            self.ups.append(nn.ModuleList([
                ResidualBlock(dim_out + dim_in, dim_out, time_emb_dim=time_emb_dim),
                ResidualBlock(dim_out + dim_in, dim_out, time_emb_dim=time_emb_dim),
                Upsample(dim_out, dim_in) if not is_last else nn.Conv1d(dim_out, dim_in, 3, padding=1)
            ]))
            
        self.final_res_block = ResidualBlock(dim * 2, dim, time_emb_dim=time_emb_dim)
        self.final_conv = nn.Conv1d(dim, out_channels, 1)

    def forward(self, x, time, cond=None):
        t = self.time_mlp(time)
        x = self.init_conv(x)
        r = x.clone()
        
        h = []
        for block1, block2, downsample in self.downs:
            x = block1(x, t, cond)
            h.append(x)
            x = block2(x, t, cond)
            h.append(x)
            x = downsample(x)
            
        x = self.mid_block1(x, t, cond)
        x = self.mid_block2(x, t, cond)
        
        for block1, block2, upsample in self.ups:
            h_item = h.pop()
            if x.shape[-1] != h_item.shape[-1]:
                diff = h_item.shape[-1] - x.shape[-1]
                x = F.pad(x, (0, diff)) if diff > 0 else x[:, :, :h_item.shape[-1]]
            x = torch.cat((x, h_item), dim=1)
            x = block1(x, t, cond)
            
            h_item = h.pop()
            if x.shape[-1] != h_item.shape[-1]:
                diff = h_item.shape[-1] - x.shape[-1]
                x = F.pad(x, (0, diff)) if diff > 0 else x[:, :, :h_item.shape[-1]]
            x = torch.cat((x, h_item), dim=1)
            x = block2(x, t, cond)
            x = upsample(x)
            
        if x.shape[-1] != r.shape[-1]:
            diff = r.shape[-1] - x.shape[-1]
            x = F.pad(x, (0, diff)) if diff > 0 else x[:, :, :r.shape[-1]]
        x = torch.cat((x, r), dim=1)
        x = self.final_res_block(x, t, cond)
        
        return self.final_conv(x)
