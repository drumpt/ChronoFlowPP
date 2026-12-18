"""Paper-faithful TimeVQVAE baseline (Lee et al., ICML 2023).

Public API re-exported here so configs using
``target: models.baselines.timevqvae.TimeVQVAE`` work.
"""

from models.baselines.timevqvae.timevqvae import TimeVQVAE

__all__ = ["TimeVQVAE"]
