import copy
import os
import unittest

import torch

from models.baselines.irregular_vae import LatentODEGenerator, LatentODEGeneratorGraph


def equivalence_case(device, poisson, trajectories=1, kl_coef=1., precision_rescue=False,
                     observed_outputs=False):
    torch.manual_seed(991)
    reference = LatentODEGenerator(101, 3, 40, max_occasions=16, latents=4,
                                   units=16, rec_dims=8, poisson=poisson,
                                   iwae_samples=trajectories).to(device)
    fast = LatentODEGenerator(101, 3, 40, max_occasions=16, latents=4,
                              units=16, rec_dims=8, poisson=poisson,
                              iwae_samples=trajectories, implementation='fast').to(device)
    fast.load_state_dict(reference.state_dict(), strict=True)
    if observed_outputs:
        from models.baselines.latent_ode_fast import enable_observed_rows_outputs
        enable_observed_rows_outputs(fast.net)
    if precision_rescue:
        from models.baselines.latent_ode_fast import enable_scripted_kernels, enable_z0_precision_rescue
        enable_scripted_kernels(fast.net)
        enable_z0_precision_rescue(fast.net)
    x = torch.randn(2, 101, 3, device=device)
    mask = torch.zeros_like(x, dtype=torch.bool)
    # Includes short/long intervals, simultaneous measurements, zero values,
    # absent features, different patient patterns, and both window endpoints.
    mask[0, [0, 1, 2, 40, 41, 70, 100], :2] = True
    mask[1, [3, 4, 70], 0] = True
    x[0, 0, 0] = 0
    results = []
    counts = []
    for model in (reference, fast):
        counter = [0, 0]
        def count_encoder(module, inputs):
            counter[0] += 1
        def count_decoder(module, inputs):
            counter[1] += 1
        handles = [model.net.encoder_z0.z0_diffeq_solver.ode_func.register_forward_pre_hook(count_encoder),
                   model.net.diffeq_solver.ode_func.register_forward_pre_hook(count_decoder)]
        torch.manual_seed(17)
        if device.type == 'cuda':
            torch.cuda.manual_seed_all(17)
        loss = model(x, obs_mask=mask, kl_coef=kl_coef)
        loss.backward()
        results.append((loss.detach(), {n: p.grad.detach().clone() for n, p in model.named_parameters()
                                       if p.grad is not None}, copy.deepcopy(model.last_losses)))
        counts.append(counter)
        for handle in handles:
            handle.remove()
    torch.testing.assert_close(results[0][0], results[1][0], rtol=2e-5, atol=2e-5)
    assert counts[0] == counts[1], (counts[0], counts[1])
    assert results[0][1].keys() == results[1][1].keys()
    worst = 0.
    for name in results[0][1]:
        a, b = results[0][1][name], results[1][1][name]
        torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-5, msg=name)
        worst = max(worst, float((a-b).abs().max()))
    # Same weights/noise and unchanged prior solver must give the same sample.
    tau = torch.tensor([[0., .2, 1.], [.1, .6, 1.]], device=device)
    panel = torch.ones(2, 3, 3, device=device, dtype=torch.bool)
    samples = []
    for model in (reference, fast):
        torch.manual_seed(118)
        samples.append(model.sample_values(tau, panel, panel[..., 0]))
    torch.testing.assert_close(samples[0], samples[1], rtol=0, atol=0)
    return dict(device=str(device), poisson=poisson, trajectories=trajectories,
                reference_loss=float(results[0][0]), fast_loss=float(results[1][0]),
                max_gradient_abs_error=worst, encoder_nfe=counts[0][0], decoder_nfe=counts[0][1])


class LatentODEFastTests(unittest.TestCase):
    def test_observed_outputs_preserve_loss_gradients_nfe_and_prior(self):
        for poisson in (False, True):
            for coefficient in (0., .5, 1.):
                equivalence_case(torch.device('cpu'), poisson, 3, kl_coef=coefficient,
                                 observed_outputs=True)

    def test_precision_rescue_recovers_cancellation_without_scale_floor(self):
        from models.baselines.latent_ode_fast import PrecisionRescueZ0Transform
        projection = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Tanh(),
                                         torch.nn.Linear(1, 2))
        with torch.no_grad():
            projection[0].weight.fill_(1)
            projection[0].bias.zero_()
            projection[2].weight.fill_(1)
            projection[2].bias[0] = 0
            projection[2].bias[1] = -torch.tensor(1.).tanh()
        x = torch.ones(1, 1)
        original = projection(x)
        self.assertEqual(float(original[0, 1]), 0.)
        precise = copy.deepcopy(projection).double()(x.double()).float()
        projection.__class__ = PrecisionRescueZ0Transform
        recovered = projection(x)
        torch.testing.assert_close(recovered[:, :1], original[:, :1], rtol=0, atol=0)
        torch.testing.assert_close(recovered[:, 1:], precise[:, 1:], rtol=0, atol=0)
        self.assertNotEqual(float(recovered[0, 1]), 0.)
        recovered.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in projection.parameters()))

    def test_poisson_rate_checkpoint_chunks_preserve_outputs_and_gradients(self):
        from models.baselines.latent_ode_fast import CheckpointedPoissonRate
        torch.manual_seed(823)
        original = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.Tanh(),
                                       torch.nn.Linear(16, 3))
        chunked = copy.deepcopy(original)
        chunked.__class__ = CheckpointedPoissonRate
        chunked.chunk_size = 32
        data = torch.randn(3, 4, 45, 4)
        outputs = []
        for network in (original, chunked):
            x = data.clone().requires_grad_()
            y = network(x)
            y.square().mean().backward()
            outputs.append((y.detach(), x.grad, [p.grad for p in network.parameters()]))
        torch.testing.assert_close(outputs[0][0], outputs[1][0], rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(outputs[0][1], outputs[1][1], rtol=2e-5, atol=2e-6)
        for a, b in zip(outputs[0][2], outputs[1][2]):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
        self.assertEqual(original.state_dict().keys(), chunked.state_dict().keys())
        with torch.no_grad():
            torch.testing.assert_close(original(data), chunked(data), rtol=0, atol=0)

    @unittest.skipUnless(os.environ.get('CHRONOFLOW_TEST_CUDA_GRAPHS') == '1'
                         and torch.cuda.is_available(), 'explicit CUDA graph test opt-in required')
    def test_graph_updates_variable_shapes_rng_cache_and_pending_backward(self):
        for poisson in (False, True):
            torch.manual_seed(922)
            kwargs = dict(seq_length=193, feature_size=3, max_events=600,
                          max_occasions=193, latents=4, units=16, rec_dims=8,
                          poisson=poisson, implementation='fast', iwae_samples=3)
            reference = LatentODEGenerator(**kwargs).cuda()
            graph = LatentODEGeneratorGraph(**kwargs).cuda()
            graph.load_state_dict(reference.state_dict(), strict=True)
            models = (reference, graph)
            optimizers = [torch.optim.Adamax(model.parameters(), lr=1e-3) for model in models]
            cached = None
            for step, (batch, stride) in enumerate(((8, 1), (8, 3), (8, 2),
                                                   (3, 1), (8, 1), (8, 2))):
                # Re-pair weights and Adamax state before each update. Captures
                # must read updated parameter storage, while independent FP32
                # optimizer trajectories need not stay bitwise identical.
                graph.load_state_dict(reference.state_dict())
                optimizers[1].load_state_dict(copy.deepcopy(optimizers[0].state_dict()))
                x = torch.randn(batch, 193, 3, device='cuda')
                mask = torch.zeros_like(x, dtype=torch.bool)
                mask[:, ::stride, 0] = True
                mask[:, :, 1:] = (torch.rand_like(x[:, :, 1:]) > .6) & mask[:, :, :1]
                losses, gradients, rngs = [], [], []
                for model, optimizer in zip(models, optimizers):
                    torch.manual_seed(21 + step)
                    optimizer.zero_grad(set_to_none=True)
                    loss = model(x, obs_mask=mask, kl_coef=.5)
                    loss.backward()
                    losses.append(loss.detach())
                    gradients.append({n: p.grad.clone() for n, p in model.named_parameters()
                                      if p.grad is not None})
                    rngs.append(torch.cuda.get_rng_state())
                    optimizer.step()
                torch.testing.assert_close(losses[0], losses[1], rtol=2e-5, atol=2e-5)
                for name, gradient in gradients[0].items():
                    torch.testing.assert_close(gradient, gradients[1][name],
                                               rtol=5e-4, atol=5e-5, msg=name)
                for a, b in zip(reference.parameters(), graph.parameters()):
                    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-5)
                self.assertTrue(torch.equal(rngs[0], rngs[1]))
                current = graph.net.encoder_z0._cuda_graph_cache
                self.assertFalse(current.inflight)
                if cached is not None:
                    self.assertIs(current, cached)
                cached = current

            copied = copy.deepcopy(graph)
            self.assertIsNone(copied.net.encoder_z0.__dict__.get('_cuda_graph_cache'))
            self.assertEqual(reference.state_dict().keys(), copied.state_dict().keys())
            for a, b in zip(graph.parameters(), copied.parameters()):
                self.assertNotEqual(a.data_ptr(), b.data_ptr())
            del copied
            # Compare identical weights when testing graph activation/gradient
            # lifetime, independently of earlier FP32 optimizer rounding.
            graph.load_state_dict(reference.state_dict())
            # An all-but-one-feature-absent case also compares losses/gradients.
            # Tiny cancellation gradients can be magnified by Adamax's epsilon;
            # this check deliberately does not assert bitwise optimizer paths.
            sparse_mask = mask.clone()
            sparse_mask[:, :, 1:] = False
            gradients, losses = [], []
            for model in models:
                model.zero_grad(set_to_none=True)
                torch.manual_seed(119)
                loss = model(x, obs_mask=sparse_mask, kl_coef=.5)
                loss.backward()
                losses.append(loss.detach())
                gradients.append({n: p.grad.clone() for n, p in model.named_parameters()
                                  if p.grad is not None})
            torch.testing.assert_close(losses[0], losses[1], rtol=2e-5, atol=2e-5)
            for name, gradient in gradients[0].items():
                torch.testing.assert_close(gradient, gradients[1][name],
                                           rtol=5e-4, atol=5e-5, msg=name)
            for overlapping in (False, True):
                gradients = []
                for model in models:
                    model.zero_grad(set_to_none=True)
                    torch.manual_seed(901)
                    if overlapping:
                        first = model(x, obs_mask=mask, kl_coef=.5)
                        second = model(x * .7, obs_mask=mask, kl_coef=.5)
                        (first + second).backward()
                    else:
                        for micro in range(4):
                            (model(x * (.8 + .1 * micro), obs_mask=mask, kl_coef=.5) / 4).backward()
                    gradients.append({n: p.grad.clone() for n, p in model.named_parameters()
                                      if p.grad is not None})
                for name, gradient in gradients[0].items():
                    torch.testing.assert_close(gradient, gradients[1][name],
                                               rtol=5e-4, atol=5e-5, msg=name)
                self.assertFalse(cached.inflight)

    def test_dense_decoder_interpolation_preserves_values_gradients_and_nfe(self):
        for poisson in (False, True):
            torch.manual_seed(81)
            reference = LatentODEGenerator(301, 3, 40, latents=4, units=16,
                                           rec_dims=8, poisson=poisson)
            fast = LatentODEGenerator(301, 3, 40, latents=4, units=16,
                                      rec_dims=8, poisson=poisson, implementation='fast')
            fast.load_state_dict(reference.state_dict(), strict=True)
            initial = torch.randn(3, 2, 11 if poisson else 4)
            times = torch.linspace(0, 1, 301).square()
            for reverse in (False, True):
                outputs = []
                for model in (reference, fast):
                    model.zero_grad(set_to_none=True)
                    state = initial.clone().requires_grad_()
                    calls = [0]

                    def count(module, inputs):
                        calls[0] += 1

                    handle = model.net.diffeq_solver.ode_func.register_forward_pre_hook(count)
                    prediction = model.net.diffeq_solver(state, times.flip(0) if reverse else times)
                    prediction.square().mean().backward()
                    handle.remove()
                    gradients = {name: p.grad.clone() for name, p in model.named_parameters()
                                 if p.grad is not None}
                    outputs.append((prediction.detach(), state.grad, gradients, calls[0]))
                torch.testing.assert_close(outputs[0][0], outputs[1][0], rtol=0, atol=0)
                torch.testing.assert_close(outputs[0][1], outputs[1][1], rtol=2e-4, atol=2e-5)
                self.assertEqual(outputs[0][3], outputs[1][3])
                self.assertEqual(outputs[0][2].keys(), outputs[1][2].keys())
                for name, gradient in outputs[0][2].items():
                    torch.testing.assert_close(gradient, outputs[1][2][name],
                                               rtol=2e-4, atol=2e-5, msg=name)

    def test_forward_gradients_nfe_and_prior_match_reference(self):
        for poisson in (False, True):
            for trajectories in (1, 3):
                equivalence_case(torch.device('cpu'), poisson, trajectories)

    def test_native_kl_warmup_preserves_reference_loss_and_gradients(self):
        for poisson in (False, True):
            for coefficient in (0., .5):
                equivalence_case(torch.device('cpu'), poisson, 3, kl_coef=coefficient)

    def test_scripted_precision_rescue_keeps_regular_reference_execution(self):
        for poisson in (False, True):
            equivalence_case(torch.device('cpu'), poisson, 3, kl_coef=.5, precision_rescue=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
