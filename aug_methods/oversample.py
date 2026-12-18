"""Class-balanced oversampling on top of (real + synthetic) pool.

Picks `n_target = max class count in real` samples per class from the union of
real + synthetic, with replacement.
"""
import numpy as np

from aug_methods._helpers import concat_set_dicts, index_set_dict
from utils.set_metrics import random_choice


def build(real_set, real_labels, fake_set, fake_labels, rng):
    combined_set = concat_set_dicts(real_set, fake_set)
    combined_labels = np.concatenate([real_labels, fake_labels], axis=0)

    classes, counts = np.unique(real_labels, return_counts=True)
    n_target = int(counts.max())
    parts_idx = []
    for cls in classes:
        idx = np.where(combined_labels == cls)[0]
        parts_idx.append(random_choice(rng, idx, n_target))
    chosen = np.concatenate(parts_idx)
    return index_set_dict(combined_set, chosen), combined_labels[chosen]
