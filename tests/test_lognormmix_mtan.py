import unittest
from unittest.mock import patch

import torch

from models.baselines.lognormmix import MarkedLogNormMix
from models.baselines.lognormmix_mtan import MarkedLogNormMixMTAN


class LogNormMixMTANTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12345)
        self.model = MarkedLogNormMixMTAN(
            8, 3, 12, max_occasions=8, hidden_size=16, mixtures=2,
            value_params=dict(latent_dim=4, num_ref_points=8, iwae_samples=2))
        self.x = torch.zeros(2, 8, 3)
        self.mask = torch.zeros_like(self.x, dtype=torch.bool)
        self.mask[:, [0, 2, 5], 0] = True
        self.mask[:, 2, 2] = True

    def test_both_components_train_and_missing_placeholders_do_not_matter(self):
        torch.manual_seed(9)
        loss = self.model(self.x, self.mask, kl_coef=.25)
        torch.manual_seed(9)
        missing_nan_loss = self.model(
            self.x.masked_fill(~self.mask, float('nan')), self.mask, kl_coef=.25)
        torch.testing.assert_close(loss, missing_nan_loss)
        loss.backward()
        for component in [self.model.rnn, self.model.mtan.encoder, self.model.mtan.decoder]:
            grads = [p.grad for p in component.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(g.abs().sum().item() for g in grads), 0.)

    def test_pattern_weights_and_rng_can_be_shared_with_existing_baseline(self):
        pattern = MarkedLogNormMix(8, 3, 12, max_occasions=8, hidden_size=16, mixtures=2)
        pattern.load_state_dict({k: v for k, v in self.model.state_dict().items()
                                 if not k.startswith('mtan.')}, strict=True)
        torch.manual_seed(17)
        expected = pattern.sample_pattern(4)
        torch.manual_seed(17)
        actual = self.model.sample_pattern(4)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_prior_generation_never_encodes_values_and_keeps_observed_zero(self):
        tau = torch.tensor([[0., .5], [0., .5]])
        panel = torch.ones(2, 2, 3, dtype=torch.bool)
        valid = torch.ones(2, 2, dtype=torch.bool)
        with patch.object(self.model, 'sample_pattern', return_value=(tau, panel, valid)), \
             patch.object(self.model.mtan.encoder, 'forward', side_effect=AssertionError('value leak')):
            out = self.model.sample(2, return_details=True)
            self.assertTrue(torch.isfinite(out['events']).all())
            with patch.object(self.model.mtan.decoder, 'forward', return_value=torch.zeros(2, 2, 3)):
                self.model.mtan.obs_std = 0.
                zeros = self.model.sample(2, return_details=True)
            self.assertTrue(zeros['has_values'])
            self.assertTrue((zeros['event_mask'].sum(1) == 6).all())
            self.assertTrue((zeros['events'][..., 0] == 0).all())


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
