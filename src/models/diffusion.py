import torch
import torch.nn as nn
import torch.nn.functional as F

def get_beta_schedule(schedule, num_diffusion_timesteps, beta_start=1e-4, beta_end=0.02):
    if schedule == "linear":
        return torch.linspace(beta_start, beta_end, num_diffusion_timesteps)
    elif schedule == "cosine":
        steps = num_diffusion_timesteps + 1
        x = torch.linspace(0, num_diffusion_timesteps, steps)
        alphas_cumprod = torch.cos(((x / num_diffusion_timesteps) + 0.008) / 1.008 * torch.pi / 2) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    else:
        raise NotImplementedError(f"unknown schedule: {schedule}")

class GaussianDiffusion(nn.Module):
    def __init__(self, denoise_model, num_timesteps=1000, schedule="linear"):
        super().__init__()
        self.model = denoise_model
        self.num_timesteps = num_timesteps
        
        betas = get_beta_schedule(schedule, num_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        
        # used for reverse process
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance)
        
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        self.register_buffer("posterior_mean_coef1", betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        self.register_buffer("posterior_mean_coef2", (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod))

    def q_sample(self, x_start, t, noise=None):
        """
        Diffuse the audio (forward process): q(x_t | x_0)
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alp_cumprod = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_one_minus_alp_cumprod = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)

        return sqrt_alp_cumprod * x_start + sqrt_one_minus_alp_cumprod * noise

    def p_losses(self, x_start, t, cond, noise=None):
        """
        Calculate loss for training: L = || eps - eps_theta(x_t, t, cond) ||^2
        """
        if noise is None:
            noise = torch.randn_like(x_start)
            
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_noise = self.model(x_noisy, t, cond)
        
        loss = F.mse_loss(predicted_noise, noise)
        return loss

    def p_sample(self, x, t, cond, t_index):
        """
        Sample from the model (reverse process step)
        """
        # Predict noise
        pred_noise = self.model(x, t, cond)
        
        betas_t = self.betas[t].view(-1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_recip_alphas_t = self.sqrt_recip_alphas[t].view(-1, 1, 1)
        
        # Compute mean
        model_mean = sqrt_recip_alphas_t * (x - betas_t * pred_noise / sqrt_one_minus_alphas_cumprod_t)

        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = self.posterior_variance[t].view(-1, 1, 1)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def p_sample_loop(self, shape, cond, device="cuda"):
        """
        Generate audio from noise
        """
        b = shape[0]
        # Start from pure noise
        x = torch.randn(shape, device=device)
        
        # Iterate over timesteps from T down to 1
        for i in reversed(range(0, self.num_timesteps)):
            t = torch.full((b,), i, device=device, dtype=torch.long)
            x = self.p_sample(x, t, cond, i)
            
        return x

    @torch.no_grad()
    def forward(self, shape, cond, device="cuda", **kwargs):
        """
        Synthesize audio given mel condition.
        """
        return self.p_sample_loop(shape, cond, device)
