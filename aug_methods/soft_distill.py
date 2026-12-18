"""Same set composition as `append`; soft labels + sample weights are constructed
upstream (in aug_evaluate) and forwarded to the classifier trainer."""
from aug_methods.append import build as _append_build


def build(real_set, real_labels, fake_set, fake_labels, rng):
    return _append_build(real_set, real_labels, fake_set, fake_labels, rng)
