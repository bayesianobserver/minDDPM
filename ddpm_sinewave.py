import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


def sample_sinewave(
    batch_size,
    L = 1000,
    amp_range=(0.5, 1.5),
    freq_range=(1.0, 5.0),
    phase_range=(0, 2 * torch.pi),
    noise_std=0.0,
):
    """
    Returns:
        x: shape (B, L)
    """
    
    t = torch.linspace(0, 1, L)

    B = batch_size

    A = torch.empty(B).uniform_(*amp_range)
    f = torch.empty(B).uniform_(*freq_range)
    phi = torch.empty(B).uniform_(*phase_range)

    # reshape for broadcasting
    A = A[:, None]
    f = f[:, None]
    phi = phi[:, None]

    x = A * torch.sin(2 * torch.pi * f * t + phi)

    if noise_std > 0:
        x = x + noise_std * torch.randn_like(x)

    return x




def q_sample(x0, t, noise, alpha_bar):
    """
    x0: (B, L)
    t:  (B,) integer timesteps
    noise: (B, L)
    """
    a_bar = alpha_bar[t].unsqueeze(1)
    return torch.sqrt(a_bar) * x0 + torch.sqrt(1 - a_bar) * noise





# Create a CNN based denoiser
class Denoiser(nn.Module):
    def __init__(self, L):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=4, kernel_size = 15, groups = 1, padding = 7)  # (B, 4, L)
        self.conv2 = nn.Conv1d(in_channels=4, out_channels=16, kernel_size = 15, groups = 4, padding = 7) # (B, 16, L)
        self.conv3 = nn.Conv1d(in_channels=16, out_channels=1, kernel_size = 1, groups = 1) # (B, 16, L)
        self.mlp = nn.Sequential(nn.Linear(1, int(L/2)), 
                                 nn.ReLU(), 
                                 nn.Linear(int(L/2), L))

    def forward(self, x, t, T):
        t = t.float().unsqueeze(1) / T  # normalize t
        t = self.mlp(t).unsqueeze(1)
        
        x = x.unsqueeze(1)
        
        x = self.conv1(x)
        x = x + t
        
        x = self.conv2(x)
        x = x + t

        x = self.conv3(x)
        x = x + t
        
        return x.squeeze(dim=1)



@torch.no_grad()
def sample_ddpm(n, L, T, model, alphas, alpha_bar, betas):
    x = torch.randn(n, L)

    for t in reversed(range(T)):
        t_batch = torch.full((n,), t)
        eps_hat = model(x, t_batch, T)

        a = alphas[t]
        a_bar = alpha_bar[t]
        beta = betas[t]

        mean = (1 / torch.sqrt(a)) * (
            x - (beta / torch.sqrt(1 - a_bar)) * eps_hat
        )

        if t > 0:
            x = mean + torch.sqrt(beta) * torch.randn_like(x)
        else:
            x = mean

    return x

