"""Paper-faithful TarDiff (Deng et al., KDD 2025).

A downstream-classifier-aware generative augmentation method, grouped here
alongside the simpler ``append`` / ``oversample`` / etc. strategies.
"""

from aug_methods.tardiff.tardiff import TarDiff

__all__ = ["TarDiff"]
