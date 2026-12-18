"""Augmentation strategies for downstream classifier training.

Each strategy lives in its own submodule and exposes a ``build()`` function
with signature::

    build(real_set, real_labels, fake_set, fake_labels, rng) -> (set_dict, labels)

The ``build_aug_set`` dispatcher picks one by name. ``AUG_METHODS`` is the
canonical list of supported names.

The ``tardiff/`` subpackage is a heavier method (a generative model that
optimises for downstream classifier accuracy via influence functions); it
does not follow the simple ``build()`` interface and is consumed directly by
the downstream evaluation pipeline.
"""
from __future__ import annotations

import numpy as np

from aug_methods import (
    none,
    synthetic_only,
    append,
    soft_distill,
    full_distill,
    oversample,
    real_syn_mixup,
    minority_only,
)


AUG_METHODS = (
    "none",
    "append",
    "oversample",
    "synthetic_only",
    "minority_only",
    "soft_distill",
    "full_distill",
    "real_syn_mixup",
)


_DISPATCH = {
    "none": none.build,
    "synthetic_only": synthetic_only.build,
    "append": append.build,
    "soft_distill": soft_distill.build,
    "full_distill": full_distill.build,
    "oversample": oversample.build,
    "real_syn_mixup": real_syn_mixup.build,
    "minority_only": minority_only.build,
}


def build_aug_set(real_set, real_labels, fake_set, fake_labels,
                  aug_method: str, seed: int):
    if aug_method not in _DISPATCH:
        raise ValueError(
            f"Unknown aug_method '{aug_method}'. Choose from: {AUG_METHODS}"
        )
    rng = np.random.default_rng(seed)
    return _DISPATCH[aug_method](real_set, real_labels, fake_set, fake_labels, rng)
