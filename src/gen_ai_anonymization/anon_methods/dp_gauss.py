from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri


# Public maxima published with the CICIoT2023 dataset.
CIC_MAXIMA = {
    "flow_duration": 394357.207, "Header_Length": 9907147.75,
    "Protocol Type": 47.0, "Duration": 255.0, "Rate": 8388608.0,
    "Srate": 8388608.0, "Drate": 29.7152249,
    "fin_flag_number": 1.0, "syn_flag_number": 1.0, "rst_flag_number": 1.0,
    "psh_flag_number": 1.0, "ack_flag_number": 1.0, "ece_flag_number": 1.0,
    "cwr_flag_number": 1.0, "ack_count": 7.7, "syn_count": 12.87,
    "fin_count": 248.32, "urg_count": 4401.7, "rst_count": 9613.0,
    "HTTP": 1.0, "HTTPS": 1.0, "DNS": 1.0, "Telnet": 1.0, "SMTP": 1.0,
    "SSH": 1.0, "IRC": 1.0, "TCP": 1.0, "UDP": 1.0, "DHCP": 1.0,
    "ARP": 1.0, "ICMP": 1.0, "IPv": 1.0, "LLC": 1.0,
    "Tot sum": 127335.8, "Min": 13583.0, "Max": 49014.0, "AVG": 13583.0,
    "Std": 12385.2391, "Tot size": 13583.0, "IAT": 167639436.0,
    "Number": 15.0, "Magnitue": 164.821115, "Radius": 17551.2708,
    "Covariance": 154902159.0, "Variance": 1.0, "Weight": 244.6,
}


@dataclass(frozen=True)
class GaussianAnonymizer:
    columns: tuple[str, ...]
    alpha: float = 0.05
    beta: float = 0.50
    max_norm: float = 1.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if not (0 < self.alpha < 1 and 0 < self.beta < 1 - self.alpha):
            raise ValueError("Alpha and beta must be positive with alpha + beta < 1.")
        if not np.isfinite(self.max_norm) or self.max_norm <= 0:
            raise ValueError("The public L2 bound must be positive and finite.")
        if len(set(self.columns)) != len(self.columns) or set(self.columns) != set(CIC_MAXIMA):
            raise ValueError("Feature columns must match the public CICIoT2023 schema.")

    @property
    def noise_std(self) -> float:
        sensitivity = 2 * self.max_norm
        return sensitivity / (ndtri(1 - self.alpha) - ndtri(self.beta))

    def transform(self, features: np.ndarray) -> np.ndarray:
        if features.ndim != 2 or features.shape[1] != len(self.columns):
            raise ValueError("Features must match the configured CICIoT2023 columns.")
        result = np.array(features, dtype=np.float32, copy=True)
        maxima = np.array([CIC_MAXIMA[column] for column in self.columns], dtype=np.float32)
        np.nan_to_num(result, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(result, 0, maxima, out=result)
        np.log1p(result, out=result)
        result /= np.log1p(maxima)
        norms = np.linalg.norm(result, axis=1)
        factors = np.minimum(1.0, self.max_norm / np.maximum(norms, self.max_norm))
        result *= factors[:, None]
        return result

    def anonymize(self, features: np.ndarray) -> np.ndarray:
        result = self.transform(features)
        rng = np.random.default_rng(self.seed)
        for start in range(0, len(result), 8192):
            stop = min(start + 8192, len(result))
            noise = rng.normal(0.0, self.noise_std, size=result[start:stop].shape)
            result[start:stop] += noise.astype(np.float32)
        return result
