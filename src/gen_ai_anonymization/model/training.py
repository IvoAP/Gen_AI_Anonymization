from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
import torch
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from .dp_tal import LatentGenerator, ModelConfig
from .noise_calibration import calibrate_noise


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 10
    batch_size: int = 1024
    learning_rate: float = 0.001
    max_grad_norm: float = 1.0
    alpha: float = 0.05
    beta: float = 0.50
    grid_step: float = 1e-4
    beta_tolerance: float = 1e-3
    synthetic_samples: int = 100_000
    internal_classifier_samples: int = 10_000
    internal_classifier_epochs: int = 5
    device: str = "cpu"
    seed: int = 42
    secure_rng: bool = False


def _validate_configs(
    features: np.ndarray,
    labels: np.ndarray,
    model_config: ModelConfig,
    config: TrainingConfig,
) -> None:
    if features.ndim != 2 or labels.ndim != 1 or len(features) != len(labels):
        raise ValueError("Features must be a matrix aligned with a one-dimensional label array.")
    if not len(features) or not np.isfinite(features).all():
        raise ValueError("Training features must be nonempty and finite.")
    if np.min(labels) < 0 or len(np.unique(labels)) < 2:
        raise ValueError("Labels must contain at least two classes encoded from zero.")
    if config.epochs < 1 or config.batch_size < 1 or config.learning_rate <= 0:
        raise ValueError("Epochs and batch size must be positive and learning rate nonzero.")
    if config.max_grad_norm <= 0:
        raise ValueError("Gradient clipping norm must be positive.")
    if config.synthetic_samples < 2 or config.internal_classifier_samples < 2:
        raise ValueError("At least two synthetic samples are required.")
    if config.internal_classifier_epochs < 1:
        raise ValueError("Internal classifier epochs must be positive.")
    if min(model_config.kl_weight, model_config.geometry_weight, model_config.prior_weight) < 0:
        raise ValueError("Loss weights must be nonnegative.")


def _train_internal_classifier(model: LatentGenerator, config: TrainingConfig) -> None:
    device = next(model.parameters()).device
    model.classifier = nn.Sequential(
        nn.Linear(model.config.latent_dim, model.config.hidden_dim),
        nn.SiLU(),
        nn.Linear(model.config.hidden_dim, model.class_means.num_embeddings),
    ).to(device)
    rng = torch.Generator(device=device).manual_seed(config.seed + 1)
    labels = (
        torch.arange(config.internal_classifier_samples, device=device)
        % model.class_means.num_embeddings
    )
    labels = labels[torch.randperm(len(labels), device=device, generator=rng)]
    with torch.no_grad():
        synthetic = model.sample(labels, generator=rng)
    loader = DataLoader(
        TensorDataset(synthetic, labels),
        batch_size=min(config.batch_size, len(labels)),
        shuffle=True,
    )
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()
    model.classifier.train()
    for _ in range(config.internal_classifier_epochs):
        for latent, target in loader:
            optimizer.zero_grad()
            criterion(model.classifier(latent), target).backward()
            optimizer.step()


def train_generator(
    features: np.ndarray,
    labels: np.ndarray,
    n_classes: int,
    model_config: ModelConfig,
    config: TrainingConfig,
) -> tuple[LatentGenerator, dict]:
    _validate_configs(features, labels, model_config, config)
    if np.max(labels) >= n_classes:
        raise ValueError("A label is outside the configured class range.")
    if len(np.unique(labels)) != n_classes:
        raise ValueError("Every configured class must be represented in the training fold.")

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    features = np.ascontiguousarray(features, dtype=np.float32)
    labels = np.ascontiguousarray(labels, dtype=np.int64)
    batch_size = min(config.batch_size, len(features))
    dataset = TensorDataset(torch.from_numpy(features), torch.from_numpy(labels))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    sample_rate = 1 / len(loader)
    steps = config.epochs * len(loader)
    print("DP-TAL | calibrando ruido...", flush=True)
    noise_multiplier, beta_bound = calibrate_noise(
        alpha=config.alpha,
        beta=config.beta,
        sample_rate=sample_rate,
        steps=steps,
        grid_step=config.grid_step,
        beta_tolerance=config.beta_tolerance,
    )

    model = LatentGenerator(features.shape[1], n_classes, model_config).to(config.device)
    ModuleValidator.validate(model, strict=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    engine = PrivacyEngine(accountant="rdp", secure_mode=config.secure_rng)
    private_model, optimizer, private_loader = engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=loader,
        noise_multiplier=noise_multiplier,
        max_grad_norm=config.max_grad_norm,
        poisson_sampling=True,
    )

    start = perf_counter()
    actual_steps = 0
    for epoch in range(config.epochs):
        private_model.train()
        with tqdm(
            total=len(private_loader),
            desc=f"DP-TAL | epoca {epoch + 1}/{config.epochs}",
            unit="batch",
            mininterval=1.0,
            dynamic_ncols=True,
        ) as progress:
            for batch_features, batch_labels in private_loader:
                batch_features = batch_features.to(config.device)
                batch_labels = batch_labels.to(config.device)
                optimizer.zero_grad()
                losses = model.losses(
                    batch_features, batch_labels, private_model(batch_features, batch_labels)
                )
                (losses["total"].sum() / max(len(batch_labels), 1)).backward()
                optimizer.step()
                actual_steps += 1
                progress.update()
    if actual_steps != steps:
        raise RuntimeError(
            f"Calibrated for {steps} DP-SGD steps, but executed {actual_steps}."
        )

    model = private_model.to_standard_module()
    model.eval()
    print("DP-TAL | treinando classificador interno...", flush=True)
    _train_internal_classifier(model, config)
    model.eval()
    return model, {
        "training_seconds": perf_counter() - start,
        "noise_multiplier": noise_multiplier,
        "sample_rate": sample_rate,
        "dp_sgd_steps": actual_steps,
        "max_grad_norm": config.max_grad_norm,
        "privacy_alpha_fpr": config.alpha,
        "privacy_beta_fnr_target": config.beta,
        "privacy_beta_fnr_bound": beta_bound,
        "secure_rng": config.secure_rng,
        "privacy_scope": (
            "per-fold theoretical f-DP bound; fold composition and evaluation metrics are not "
            "covered; secure RNG is disabled unless explicitly enabled"
        ),
        "model_config": asdict(model_config),
        "training_config": asdict(config),
    }
