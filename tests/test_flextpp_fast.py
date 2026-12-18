"""Execution-only FlexTPP acceleration keeps causal likelihood and gradients."""
import copy
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from models.baselines.flextpp import FlexTPPGenerator


def _case():
    torch.manual_seed(12345)
    model = FlexTPPGenerator(12, 3, 20, max_occasions=8,
        d_model=16, n_heads=2, n_layer=2, spline_bins=4)
    # Unequal sequence lengths, simultaneous events, zero observations, NaN padding.
    x = torch.randn(4, 12, 3)
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[0, [0, 2, 5], 0] = True
    mask[1, [1, 3], :] = True
    mask[2, [0, 2, 4, 8, 10], :2] = True
    mask[3, 7, 2] = True
    x[0, 0, 0] = 0
    x = x.masked_fill(~mask, float('nan'))
    return model, x, mask


def test_fast_grammar_embedding_matches_upstream():
    model, x, mask = _case()
    tokens = model._training_tokens(x, mask)
    expected = model.net.embed(model._batch(tokens))[1]
    actual = model._training_embedding(tokens)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    probe = torch.randn_like(actual)
    params = [p for p in model.parameters() if p.requires_grad]
    expected_grads = torch.autograd.grad((expected * probe).sum(), params, allow_unused=True)
    actual_grads = torch.autograd.grad((actual * probe).sum(), params, allow_unused=True)
    for old, new in zip(expected_grads, actual_grads):
        assert (old is None) == (new is None)
        if old is not None:
            torch.testing.assert_close(new, old, atol=2e-5, rtol=2e-5)


def test_chunked_attention_loss_and_gradients_match_original_virtual_batches():
    reference, x, mask = _case()
    fast = copy.deepcopy(reference)
    fast.fast_embedding = True
    fast.attention_chunk_size = 7
    fast.virtual_loss_batch = 2
    with sdpa_kernel(SDPBackend.MATH):
        old_loss = sum(reference(x[i:i+2], obs_mask=mask[i:i+2]) / 2 for i in [0, 2])
        new_loss = fast(x, obs_mask=mask)
        old_loss.backward()
        new_loss.backward()
    torch.testing.assert_close(new_loss, old_loss, atol=2e-6, rtol=2e-6)
    for name, old in reference.named_parameters():
        new = dict(fast.named_parameters())[name]
        assert (old.grad is None) == (new.grad is None), name
        if old.grad is not None:
            torch.testing.assert_close(new.grad, old.grad, atol=3e-6, rtol=3e-5, msg=name)
    assert reference.state_dict().keys() == fast.state_dict().keys()


def test_chunking_keeps_rng_and_attention_backend_settings():
    model, x, mask = _case()
    model.attention_chunk_size = 7
    model.fast_embedding = True
    state = torch.get_rng_state()
    with sdpa_kernel(SDPBackend.MATH):
        settings = (torch.backends.cuda.flash_sdp_enabled(),
                    torch.backends.cuda.mem_efficient_sdp_enabled(),
                    torch.backends.cuda.math_sdp_enabled())
        model(x, obs_mask=mask).backward()
        assert settings == (torch.backends.cuda.flash_sdp_enabled(),
                            torch.backends.cuda.mem_efficient_sdp_enabled(),
                            torch.backends.cuda.math_sdp_enabled())
    assert torch.equal(state, torch.get_rng_state())


def test_virtual_loss_preserves_final_partial_minibatch():
    model, _, _ = _case()
    model.virtual_loss_batch = 2
    logp = -torch.arange(1, 16, dtype=torch.float32).reshape(5, 3).requires_grad_()
    finite = torch.tensor([[1,0,0], [1,1,1], [1,1,0], [1,0,0], [1,1,0]], dtype=torch.bool)
    expected = torch.stack([-logp[i:i+2][finite[i:i+2]].mean() for i in [0, 2, 4]]).mean()
    actual = model.reduce_token_nll(logp, finite)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, logp, retain_graph=True)[0],
                               torch.autograd.grad(expected, logp)[0])
    torch.testing.assert_close(model.reduce_token_nll(logp[:1], finite[:1]), -logp[:1][finite[:1]].mean())


def test_length_buckets_restore_patient_order_and_loss_weights():
    reference, x, mask = _case()
    fast = copy.deepcopy(reference)
    fast.fast_embedding = True
    fast.attention_chunk_size = 7
    fast.training_bucket_size = 2
    fast.virtual_loss_batch = 3  # Includes a final partial virtual group.
    reference.virtual_loss_batch = 3
    with sdpa_kernel(SDPBackend.MATH):
        old = reference(x, obs_mask=mask)
        new = fast(x, obs_mask=mask)
        old.backward(); new.backward()
    torch.testing.assert_close(new, old, atol=2e-6, rtol=2e-6)
    for name, p in reference.named_parameters():
        q = dict(fast.named_parameters())[name]
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(q.grad, p.grad, atol=3e-6, rtol=3e-5, msg=name)


def test_fast_targets_reuse_checkpoint_schema_and_native_normalization():
    from models.baselines.flextpp import FlexTPPGeneratorFast4, FlexTPPGeneratorFast16
    reference, x, mask = _case()
    for cls, group in [(FlexTPPGeneratorFast4, 4), (FlexTPPGeneratorFast16, 16)]:
        model = cls(12, 3, 20, max_occasions=8,
            d_model=16, n_heads=2, n_layer=2, spline_bins=4)
        model.load_state_dict(reference.state_dict(), strict=True)
        assert model.virtual_loss_batch == group
        assert model.attention_chunk_size == 512
        torch.testing.assert_close(model(x, obs_mask=mask), reference(x, obs_mask=mask), atol=2e-6, rtol=2e-6)


def test_short_dense_boundary_and_long_fallback_preserve_loss_gradients_rng():
    from unittest.mock import patch
    from models.baselines.flextpp import FlexTPPGeneratorFast16Short
    reference, x, mask = _case()
    # Single threshold at the exact longest EOS-inclusive token count.
    length = reference._training_tokens(x, mask).shape[1]
    for threshold in [length, length - 1]:
        fast = FlexTPPGeneratorFast16Short(12, 3, 20, max_occasions=8,
            d_model=16, n_heads=2, n_layer=2, spline_bins=4,
            attention_chunk_size=7, training_bucket_size=2,
            virtual_loss_batch=3, dense_short_limit=threshold)
        fast.load_state_dict(reference.state_dict())
        reference.virtual_loss_batch = 3
        reference.zero_grad(); fast.zero_grad()
        state = torch.get_rng_state()
        with sdpa_kernel(SDPBackend.MATH), patch.object(fast, '_chunked_attention', wraps=fast._chunked_attention) as chunked:
            old = reference(x, obs_mask=mask)
            new = fast(x, obs_mask=mask)
            old.backward(); new.backward()
            assert bool(chunked.call_count) == (threshold < length)
        assert torch.equal(state, torch.get_rng_state())
        torch.testing.assert_close(new, old, atol=2e-6, rtol=2e-6)
        for name, p in reference.named_parameters():
            q = dict(fast.named_parameters())[name]
            assert (p.grad is None) == (q.grad is None), name
            if p.grad is not None:
                torch.testing.assert_close(q.grad, p.grad, atol=3e-6, rtol=3e-5, msg=name)
