"""Train on synthetic data only — no real samples."""


def build(real_set, real_labels, fake_set, fake_labels, rng):
    return fake_set, fake_labels
