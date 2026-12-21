# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare LKJ correlation-prior spreads with theory in the active environment.

For an ``n x n`` LKJ(eta) matrix every correlation has prior SD
``1 / sqrt(2 * eta + n - 1)``. ``forward_sd`` summarises PyMC's prior draws and
``nuts_sd`` the density that posterior sampling uses. Run it under each
environment being compared.

Drafted by a LLM-based AI tool (Claude Code/Opus 5.5).
"""

import json

import numpy as np
import pymc as pm

SAMPLING = dict(
    draws=4000,
    tune=1500,
    chains=4,
    cores=4,
    random_seed=2,
    progressbar=False,
    target_accept=0.95,
    compute_convergence_checks=False,
)


def pair_sds(cholesky: np.ndarray) -> list[float]:
    """Return the SD of each off-diagonal correlation, pairs in row order."""
    corr = cholesky @ np.swapaxes(cholesky, -1, -2)
    rows, cols = np.triu_indices(corr.shape[-1], 1)
    return np.round(corr[:, rows, cols].std(0), 4).tolist()


def main() -> None:
    result: dict[str, object] = {"pymc": pm.__version__}
    for n, eta in ((2, 4.0), (3, 2.0), (4, 2.0)):
        with pm.Model():
            chol = pm.LKJCorr("chol", n=n, eta=eta)
            forward = pm.draw(chol, 20000, random_seed=1)
            sampled = pm.sample(**SAMPLING).posterior["chol"].values
        result[f"LKJCorr n={n} eta={eta:g}"] = {
            "theory_sd": round(float(1 / np.sqrt(2 * eta + n - 1)), 4),
            "forward_sd": pair_sds(forward),
            "nuts_sd": pair_sds(sampled.reshape(-1, n, n)),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
