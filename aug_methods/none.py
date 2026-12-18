"""Baseline: train on real data only (no synthetic)."""


def build(real_set, real_labels, fake_set, fake_labels, rng):
    return real_set, real_labels
