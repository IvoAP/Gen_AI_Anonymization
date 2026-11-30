"""Attack-aware DP-SGD noise calibration (Kulynych et al., NeurIPS 2024)."""

from math import isfinite

from riskcal.calibration.dpsgd import find_noise_multiplier_for_err_rates, get_beta_for_dpsgd


def calibrate_noise(
    *, sample_rate: float, steps: int, alpha: float, beta: float,
    grid_step: float, beta_tolerance: float,
) -> tuple[float, float]:
    """Return the noise multiplier and per-fold FNR bound at the specified FPR."""
    if not (0 < sample_rate <= 1 and steps >= 1):
        raise ValueError("Calibration requires a positive Poisson rate and at least one step.")
    if not (0 < alpha < 1 and 0 < beta < 1 - alpha):
        raise ValueError("FPR and FNR targets must be positive with alpha + beta < 1.")
    if not (grid_step > 0 and beta_tolerance > 0):
        raise ValueError("Privacy calibration grid and tolerance must be positive.")

    noise = find_noise_multiplier_for_err_rates(
        alpha=alpha, beta=beta, sample_rate=sample_rate, num_steps=steps,
        grid_step=grid_step, beta_tol=beta_tolerance,
    )
    # riskcal's numerical search may return a point just below the requested bound.
    while 0 < noise <= 50:
        bound = float(get_beta_for_dpsgd(
            noise_multiplier=noise, sample_rate=sample_rate, num_steps=steps,
            alpha=alpha, grid_step=grid_step,
        ))
        if not isfinite(bound):
            raise RuntimeError("Risk calibration returned a non-finite FNR bound.")
        if bound >= beta:
            return noise, bound
        noise *= 1.01
    raise RuntimeError("Could not reach the requested FNR target within the noise search range.")
