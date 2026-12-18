"""Concatenate synthetic samples to the real training set (1:1 mix by sample count)."""
import numpy as np

from aug_methods._helpers import concat_set_dicts


def build(real_set, real_labels, fake_set, fake_labels, rng):
    combined_set = concat_set_dicts(real_set, fake_set)
    combined_labels = np.concatenate([real_labels, fake_labels], axis=0)
    return combined_set, combined_labels
