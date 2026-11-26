"""Daily demand generators (integer, non-negative).

Every call uses its own generator ``np.random.default_rng(seed)``: the same seed always
gives the same series, and the global NumPy random state is never touched.
The continuous series is simulated first, then rounded and truncated at 0 at the end
(truncating inside the recursion would change the AR dynamics). Correlated series start
from the stationary law, after a burn-in period.

``std`` is the target *marginal* standard deviation of the series (0.4 * mu in the paper),
for both demand types.
"""
import numpy as np

# AR(1)/GARCH(1,1) parameters of the protocol (Katanyukul et al., 2012).
GARCH_PARAMS = {"phi": 0.8, "alpha_1": 0.1, "beta_1": 0.8}


def _to_int_demand(x):
    """Round to the nearest integer, then truncate at 0."""
    return np.clip(np.round(x), 0, None).astype(int)


def normal(mean, std, steps, seed):
    """i.i.d. normal demand N(mean, std^2), integer and >= 0."""
    rng = np.random.default_rng(seed)
    return _to_int_demand(rng.normal(mean, std, steps))


def AR1_GARCH(mean, steps, phi, alpha_1, beta_1, seed, std=1.0, burn=500):
    """AR(1)/GARCH(1,1) demand:
        x_t = mean + phi * (x_{t-1} - mean) + eps_t,   eps_t = sigma_t * z_t,   z_t ~ N(0, 1),
        sigma_t^2 = omega + alpha_1 * eps_{t-1}^2 + beta_1 * sigma_{t-1}^2,
    with omega = std^2 (1 - phi^2)(1 - alpha_1 - beta_1), so that Var[x_t] = std^2.
    """
    if not abs(phi) < 1:
        raise ValueError("|phi| must be < 1.")
    if alpha_1 < 0 or beta_1 < 0 or alpha_1 + beta_1 >= 1:
        raise ValueError("Need alpha_1, beta_1 >= 0 and alpha_1 + beta_1 < 1.")
    rng = np.random.default_rng(seed)
    var_eps = std**2 * (1 - phi**2)            # unconditional variance of the innovations
    omega = var_eps * (1 - alpha_1 - beta_1)
    n = steps + burn
    z = rng.standard_normal(n)
    m = np.full(n, float(mean))
    u = np.empty(n)                            # centred AR(1)/GARCH deviation
    sig2 = var_eps
    eps_prev = 0.0
    u_prev = 0.0
    for t in range(n):
        sig2 = omega + alpha_1 * eps_prev**2 + beta_1 * sig2
        eps_prev = np.sqrt(sig2) * z[t]
        u_prev = phi * u_prev + eps_prev
        u[t] = u_prev
    return _to_int_demand((m + u)[burn:])


def generate(demand_type, mean, std, steps, seed):
    """Single entry point used for every evaluation in the paper."""
    if demand_type == "iid":
        return normal(mean, std, steps, seed)
    if demand_type == "garch":
        return AR1_GARCH(mean=mean, steps=steps, seed=seed, std=std, **GARCH_PARAMS)
    raise ValueError(f"Unknown demand type {demand_type!r} (expected 'iid' or 'garch').")
