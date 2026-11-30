from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    latent_dim: int = 16
    hidden_dim: int = 64
    anchors: int = 16
    kl_weight: float = 0.01
    geometry_weight: float = 0.1
    prior_weight: float = 0.1
    prior_separation: float = 1.0
    seed: int = 42


class LatentGenerator(nn.Module):
    def __init__(self, input_dim: int, n_classes: int, config: ModelConfig):
        super().__init__()
        if min(input_dim, n_classes, config.latent_dim, config.hidden_dim, config.anchors) < 1:
            raise ValueError("Input, class, latent, hidden and anchor dimensions must be positive.")
        self.config = config
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(config.hidden_dim, config.latent_dim)
        self.logvar_head = nn.Linear(config.hidden_dim, config.latent_dim)
        self.classifier: nn.Sequential | None = None

        prior_means = torch.zeros(n_classes, config.latent_dim)
        positions = torch.arange(n_classes, dtype=torch.float32)
        if config.latent_dim == 1:
            prior_means[:, 0] = torch.linspace(
                -config.prior_separation, config.prior_separation, n_classes
            )
        else:
            angles = 2 * torch.pi * positions / n_classes
            prior_means[:, 0] = config.prior_separation * torch.cos(angles)
            prior_means[:, 1] = config.prior_separation * torch.sin(angles)
        self.register_buffer("prior_means", prior_means)
        self.class_means = nn.Embedding(n_classes, config.latent_dim)
        self.class_means.weight.data.copy_(prior_means)
        self.class_logvars = nn.Embedding(n_classes, config.latent_dim)
        nn.init.zeros_(self.class_logvars.weight)

        rng = torch.Generator().manual_seed(config.seed)
        input_anchors = torch.rand(config.anchors, input_dim, generator=rng) * 2 - 1
        projection = torch.randn(input_dim, config.latent_dim, generator=rng) / input_dim**0.5
        self.register_buffer("input_anchors", input_anchors)
        self.register_buffer("latent_anchors", input_anchors @ projection)

    def encode(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(features)
        return self.mean_head(hidden), self.logvar_head(hidden).clamp(-6, 2)

    def forward(
        self, features: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, logvar = self.encode(features)
        class_mean = self.class_means(labels)
        class_logvar = self.class_logvars(labels).clamp(-4, 4)
        return mean, logvar, class_mean, class_logvar

    def losses(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        mean, logvar, class_mean, class_logvar = outputs
        kl = 0.5 * (
            class_logvar - logvar
            + (logvar.exp() + (mean - class_mean).square()) * (-class_logvar).exp()
            - 1
        ).mean(dim=1)

        input_distances = (
            (features[:, None, :] - self.input_anchors[None, :, :]).square().mean(dim=2)
            + 1e-8
        ).sqrt()
        latent_distances = (
            (mean[:, None, :] - self.latent_anchors[None, :, :]).square().mean(dim=2)
            + 1e-8
        ).sqrt()
        geometry = (input_distances - latent_distances).square().mean(dim=1)
        prior = (
            (class_mean - self.prior_means[labels]).square().mean(dim=1)
            + class_logvar.square().mean(dim=1)
        )
        total = (
            self.config.kl_weight * kl
            + self.config.geometry_weight * geometry
            + self.config.prior_weight * prior
        )
        return {"total": total, "kl": kl, "geometry": geometry, "prior": prior}

    def sample(
        self, labels: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        labels = labels.to(device=self.class_means.weight.device, dtype=torch.long)
        if labels.numel() and (
            torch.any(labels < 0) or torch.any(labels >= self.class_means.num_embeddings)
        ):
            raise ValueError("Synthetic labels are outside the configured class range.")
        noise = torch.randn(
            len(labels), self.config.latent_dim, device=labels.device, generator=generator
        )
        return self.class_means.weight[labels] + (
            0.5 * self.class_logvars.weight[labels].clamp(-4, 4)
        ).exp() * noise


@torch.no_grad()
def encode_features(
    model: LatentGenerator, features: np.ndarray, batch_size: int = 1024
) -> np.ndarray:
    if batch_size < 1:
        raise ValueError("Encoding batch size must be positive.")
    device = next(model.parameters()).device
    chunks = []
    model.eval()
    for start in range(0, len(features), batch_size):
        batch = torch.from_numpy(features[start : start + batch_size]).to(device)
        chunks.append(model.encode(batch)[0].cpu().numpy())
    return np.concatenate(chunks) if chunks else np.empty((0, model.config.latent_dim), dtype=np.float32)


@torch.no_grad()
def generate_latents(
    model: LatentGenerator, n_samples: int, n_classes: int, seed: int
) -> tuple[np.ndarray, np.ndarray, float]:
    if n_samples < n_classes or n_classes < 2:
        raise ValueError("Synthetic sample count must cover all classes.")
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    labels = torch.arange(n_samples, device=device) % n_classes
    labels = labels[torch.randperm(n_samples, device=device, generator=rng)]
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    latent = model.sample(labels, generator=rng).cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return latent, labels.cpu().numpy(), perf_counter() - start
