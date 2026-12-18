import unittest
from unittest.mock import patch

import torch

from models.baselines.irregular_vae import MTANValue
from models.baselines.mtan_fast import _attention
from models.baselines.vendor.mtan.models import multiTimeAttention


class MTANFastTests(unittest.TestCase):
    def test_physical_batch_preserves_iwae_loss_and_gradient(self):
        torch.manual_seed(31)
        args = dict(seq_length=12, feature_size=4, max_events=24,
                    max_occasions=8, latent_dim=4, num_ref_points=8,
                    iwae_samples=3, rec_hidden=5, gen_hidden=6,
                    implementation="fast")
        full = MTANValue(**args)
        accumulated = MTANValue(**args)
        accumulated.load_state_dict(full.state_dict())
        x = torch.randn(8, 12, 4)
        mask = torch.rand_like(x) > .65
        # Couple latent draws across the two physical layouts. The IWAE
        # sample axis precedes the patient axis, so resetting one RNG alone
        # would assign different independent draws to individual patients.
        noise = torch.randn(3, 8, 8, 4)
        with patch("torch.randn", return_value=noise):
            expected = full(x, obs_mask=mask, kl_coef=.3)
        expected.backward()
        actual = 0.
        for start in range(0, 8, 2):
            with patch("torch.randn", return_value=noise[:, start:start+2]):
                loss = accumulated(x[start:start+2], obs_mask=mask[start:start+2], kl_coef=.3) / 4
            actual = actual + loss.detach()
            loss.backward()
        torch.testing.assert_close(actual, expected.detach(), atol=1e-5, rtol=1e-6)
        for a, b in zip(full.parameters(), accumulated.parameters()):
            torch.testing.assert_close(a.grad, b.grad, atol=3e-5, rtol=3e-5)

    def test_masked_attention_outputs_gradients_and_extreme_logits(self):
        torch.manual_seed(29)
        att = multiTimeAttention(7, embed_time=8, num_heads=2).double()
        for scale in (1., 1000.):
            inputs = [torch.randn(1, 2, 5, 4, dtype=torch.double, requires_grad=True),
                      (scale * torch.randn(3, 2, 6, 4, dtype=torch.double)).requires_grad_(),
                      torch.randn(3, 1, 6, 7, dtype=torch.double, requires_grad=True)]
            mask = torch.rand(3, 1, 6, 7) > .5
            mask[:, :, :, 0] = False
            expected, _ = att.attention(*inputs, mask=mask)
            actual, _ = _attention(att, *inputs, mask=mask)
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
            probe = torch.randn_like(expected)
            expected_grad = torch.autograd.grad((expected * probe).sum(), inputs)
            actual_grad = torch.autograd.grad((actual * probe).sum(), inputs)
            for a, b in zip(actual_grad, expected_grad):
                torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)

    def test_unmasked_attention_outputs_and_gradients(self):
        torch.manual_seed(30)
        att = multiTimeAttention(7, embed_time=8, num_heads=2).double()
        inputs = [torch.randn(1, 2, 5, 4, dtype=torch.double, requires_grad=True),
                  torch.randn(3, 2, 6, 4, dtype=torch.double, requires_grad=True),
                  torch.randn(3, 1, 6, 7, dtype=torch.double, requires_grad=True)]
        original, original_weights = att.attention(*inputs)
        fast, fast_weights = _attention(att, *inputs)
        torch.testing.assert_close(fast, original, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(fast_weights, original_weights, atol=1e-12, rtol=1e-12)
        probe = torch.randn_like(original)
        expected_grad = torch.autograd.grad((original * probe).sum(), inputs)
        actual_grad = torch.autograd.grad((fast * probe).sum(), inputs)
        for actual, expected in zip(actual_grad, expected_grad):
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)

    def test_model_loss_gradients_and_prior_samples_match_reference(self):
        torch.manual_seed(21)
        args = dict(seq_length=12, feature_size=4, max_events=24,
                    max_occasions=8, latent_dim=4, num_ref_points=8,
                    iwae_samples=3, rec_hidden=5, gen_hidden=6)
        reference = MTANValue(**args)
        fast = MTANValue(**args, implementation="fast")
        fast.load_state_dict(reference.state_dict(), strict=True)
        x = torch.randn(3, 12, 4)
        mask = torch.rand_like(x) > .65
        mask[:, :, -1] = False
        torch.manual_seed(101)
        reference_loss = reference(x, obs_mask=mask, kl_coef=.3)
        reference_loss.backward()
        torch.manual_seed(101)
        fast_loss = fast(x, obs_mask=mask, kl_coef=.3)
        fast_loss.backward()
        torch.testing.assert_close(fast_loss, reference_loss, atol=1e-5, rtol=1e-6)
        for ref_param, fast_param in zip(reference.parameters(), fast.parameters()):
            torch.testing.assert_close(fast_param.grad, ref_param.grad, atol=2e-5, rtol=2e-5)
        tau = torch.linspace(0, 1, 6).repeat(3, 1)
        panel = torch.ones(3, 6, 4, dtype=torch.bool)
        valid = torch.ones(3, 6, dtype=torch.bool)
        torch.manual_seed(52)
        expected = reference.sample_values(tau, panel, valid)
        expected_rng = torch.get_rng_state()
        torch.manual_seed(52)
        actual = fast.sample_values(tau, panel, valid)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
