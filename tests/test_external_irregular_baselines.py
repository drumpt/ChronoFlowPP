import unittest
from unittest.mock import patch
import torch

from models.baselines.flextpp import FlexTPPGenerator
from models.baselines.irregular_vae import MTANValue, LatentODEGenerator
from models.baselines.lognormmix import MarkedLogNormMix
from models.baselines.tfm_irregular import TFMValue


class ExternalBaselineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.x = torch.randn(2, 8, 3)
        self.mask = torch.zeros_like(self.x, dtype=torch.bool)
        self.mask[:, [0, 2, 5], 0] = True
        self.mask[:, 2, 2] = True
        self.tau = torch.tensor([[0., .2, .6], [.1, .3, .9]])
        self.panel = torch.ones(2, 3, 3, dtype=torch.bool)
        self.valid = torch.ones(2, 3, dtype=torch.bool)

    def test_flextpp_cached_decoding_matches_training_transformer(self):
        model = FlexTPPGenerator(8, 3, 8, d_model=32, n_heads=2, n_layer=2, spline_bins=4)
        tokens = model._training_tokens(self.x, self.mask)
        self.assertEqual(tokens[0, 1].item(), 1.)  # time-zero event
        self.assertTrue(torch.isnan(tokens[0, 2]))  # hurdle skips log-positive-gap
        model.eval()
        _, embedded, _ = model.net.embed(model._batch(tokens))
        expected = model.net.transformer(embedded)
        cache = [None] * model.net.depth
        actual = torch.stack([model._incremental_hidden(embedded[:, i:i+1], cache)
                              for i in range(embedded.shape[1])], 1)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        for i in range(tokens.shape[1]):
            previous = tokens[:, i - 1] if i else torch.zeros(2)
            emb = model._next_embedding(previous, (i-1) % 4 if i else 0, i % 4, i // 4)
            torch.testing.assert_close(emb, embedded[:, i:i+1])

    def test_flextpp_native_token_weighting_and_virtual_batch_equivalence(self):
        model = FlexTPPGenerator(8, 3, 8, d_model=16, n_heads=2, n_layer=1, spline_bins=4)
        logp = torch.tensor([[-1., 0., 0.], [-2., -3., -4.],
                             [-5., -6., 0.], [-7., 0., 0.]], requires_grad=True)
        finite = logp.detach() != 0
        expected = -logp[finite].mean()
        torch.testing.assert_close(model.reduce_token_nll(logp, finite), expected)
        model.virtual_loss_batch = 2
        grouped = model.reduce_token_nll(logp, finite)
        separate = torch.stack([-logp[i:i+2][finite[i:i+2]].mean() for i in (0, 2)]).mean()
        torch.testing.assert_close(grouped, separate)
        torch.testing.assert_close(torch.autograd.grad(grouped, logp, retain_graph=True)[0],
                                   torch.autograd.grad(separate, logp)[0])
        model.loss_reduction = 'sequence_mean'
        legacy = model.reduce_token_nll(logp, finite)
        self.assertNotAlmostEqual(float(legacy), float(expected))

    def test_flextpp_diagnostics_preserve_rng_and_samples(self):
        model = FlexTPPGenerator(8, 3, 8, d_model=16, n_heads=2, n_layer=1, spline_bins=4)
        torch.manual_seed(7)
        original = model.sample(4, return_details=True)
        state = torch.get_rng_state()
        torch.manual_seed(7)
        diagnostic = model.sample(4, return_diagnostics=True)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for key in ['events', 'event_mask']:
            torch.testing.assert_close(original[key], diagnostic[key], atol=0, rtol=0)
        self.assertTrue(all(reason in [1, 2, 3] for reason in diagnostic['diagnostics']['stop_reason']))

    def test_baselines_have_finite_gradients_and_prior_samples(self):
        models = [
            FlexTPPGenerator(8, 3, 8, d_model=32, n_heads=2, n_layer=2, spline_bins=4),
            MTANValue(8, 3, 8, latent_dim=4, num_ref_points=8, iwae_samples=2),
            LatentODEGenerator(8, 3, 8, latents=4, units=8, rec_dims=8),
            LatentODEGenerator(8, 3, 8, latents=4, units=8, rec_dims=8, poisson=True),
            TFMValue(8, 3, 8, hidden_width=16),
            MarkedLogNormMix(8, 3, 8, hidden_size=16, mixtures=2, with_tfm=True, hidden_width=16),
        ]
        for model in models:
            loss = model(self.x, obs_mask=self.mask)
            self.assertTrue(torch.isfinite(loss), type(model).__name__)
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()
                                if p.grad is not None), type(model).__name__)
            if isinstance(model, MTANValue):
                with patch.object(model.encoder, "forward", side_effect=AssertionError("prior sampler encoded values")):
                    samples = model.sample_values(self.tau, self.panel, self.valid)
            elif isinstance(model, TFMValue) or (isinstance(model, LatentODEGenerator) and not model.poisson):
                samples = model.sample_values(self.tau, self.panel, self.valid)
            else:
                samples = model.sample(2, return_details=True)["events"]
            self.assertTrue(torch.isfinite(samples).all(), type(model).__name__)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
