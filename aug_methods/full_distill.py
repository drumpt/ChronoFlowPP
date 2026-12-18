"""Hinton 2-loss full distillation: same set composition as `append`; real+fake both
get soft targets from the teacher ensemble. Student trained with hard CE +
lambda * KL by aug_evaluate."""
from aug_methods.append import build as _append_build


def build(real_set, real_labels, fake_set, fake_labels, rng):
    return _append_build(real_set, real_labels, fake_set, fake_labels, rng)
