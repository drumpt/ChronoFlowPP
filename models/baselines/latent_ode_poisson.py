"""Explicit full-window Poisson likelihood correction, separate from speedups.

The pinned implementation omits the compensator for patient/features with no
events. Keep its legacy mode for historical checkpoints; full mode includes
the entire observation window, including features with zero events.
"""
import torch

from models.baselines.vendor.latent_ode.latent_ode import LatentODE


def poisson_log_likelihood(log_lambda, integral, mask, mode="legacy"):
    """Return [latent draw, patient], averaging over all features as upstream."""
    if mode not in {"legacy", "full"}:
        raise ValueError("poisson_likelihood must be legacy or full")
    mask = mask.bool()
    event_term = torch.where(mask, log_lambda, 0).sum(-2)
    per_feature = event_term - integral
    if mode == "legacy":
        per_feature = torch.where(mask.any(-2), per_feature, 0)
    return per_feature.mean(-1)


class FullWindowPoissonLatentODE(LatentODE):
    """Add only the missing compensator to the unchanged reference objective.

Reuse the same reconstruction/latent draw and original loss computation. No
vendor globals or parameters are modified; temporary graph references are
released even if the reference loss raises an exception.
    """

    def get_reconstruction(self, *args, **kwargs):
        prediction, info = super().get_reconstruction(*args, **kwargs)
        missing = self.__dict__.get("_full_poisson_missing")
        if missing is not None:
            self._full_poisson_correction = torch.where(
                missing, info["int_lambda"], 0).mean()
        return prediction, info

    def compute_all_losses(self, batch_dict, n_traj_samples=1, kl_coef=1.):
        if self.use_binary_classif:
            raise ValueError("Full-window correction is defined for the generative loss")
        mask = batch_dict["mask_predicted_data"]
        if not self.use_poisson_proc or mask is None:
            return super().compute_all_losses(batch_dict, n_traj_samples, kl_coef)
        self._full_poisson_missing = ~mask.bool().any(-2)
        try:
            result = super().compute_all_losses(batch_dict, n_traj_samples, kl_coef)
            correction = self._full_poisson_correction
            result["loss"] = result["loss"] + 0.1 * correction
            result["pois_likelihood"] = result["pois_likelihood"] - correction.detach()
            return result
        finally:
            self.__dict__.pop("_full_poisson_missing", None)
            self.__dict__.pop("_full_poisson_correction", None)
