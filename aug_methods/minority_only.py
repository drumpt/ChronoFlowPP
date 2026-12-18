"""Add synthetic samples only for the minority class — leaves majority untouched."""
import numpy as np

from aug_methods._helpers import concat_set_dicts, index_set_dict


def build(real_set, real_labels, fake_set, fake_labels, rng):
    classes, counts = np.unique(real_labels, return_counts=True)
    minority_cls = int(classes[counts.argmin()])
    fake_minority_idx = np.where(fake_labels == minority_cls)[0]
    if len(fake_minority_idx) == 0:
        return real_set, real_labels

    minority_fake_set = index_set_dict(fake_set, fake_minority_idx)
    minority_fake_labels = fake_labels[fake_minority_idx]
    combined_set = concat_set_dicts(real_set, minority_fake_set)
    combined_labels = np.concatenate([real_labels, minority_fake_labels], axis=0)
    return combined_set, combined_labels
