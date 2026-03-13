import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


def sample_gmm(n):
    # mixture: 3 Gaussians
    means = torch.tensor([-4.0, 0.0, 4.0])
    stds  = torch.tensor([0.5, 0.8, 0.5])
    weights = torch.tensor([0.3, 0.4, 0.3])

    k = torch.multinomial(weights, n, replacement=True)
    x = means[k] + stds[k] * torch.randn(n)
    return x.unsqueeze(1)  # shape: (n, 1)



def q_sample(x0, t, noise, alpha_bar):
    """
    x0: (B, 1)
    t:  (B,) integer timesteps
    noise: (B, 1)
    """
    a_bar = alpha_bar[t].unsqueeze(1)
    return torch.sqrt(a_bar) * x0 + torch.sqrt(1 - a_bar) * noise


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x_t, t, T):
        t = t.float().unsqueeze(1) / T  # normalize t
        return self.net(torch.cat([x_t, t], dim=1))


@torch.no_grad()
def sample_ddpm(n):
    x = torch.randn(n, 1)

    for t in reversed(range(T)):
        t_batch = torch.full((n,), t)
        eps_hat = model(x, t_batch)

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

